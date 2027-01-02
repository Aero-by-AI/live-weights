#!/usr/bin/env python3
"""UI server for the live weight editor. Runs as root on the model's machine, port 8198.
Uses live_weights.py to read and write the GPU memory of the loaded model."""
import base64
import mmap
import copy
import difflib
import random
import bisect
import glob
import ipaddress
import zipfile
import zlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

import live_weights as pv

AQUI = os.path.dirname(os.path.abspath(__file__))
PORTA = 8198
MODELO_API = 'http://127.0.0.1:8091'
REDES = [ipaddress.ip_network(r) for r in os.environ.get('PESOS_REDES', '127.0.0.0/8').split(',')]
TRAVA = threading.Lock()
SES = {'s': None, 'pid': None}
BUSCA = {}
MAX_BUSCA = 2_000_000
EDICOES = os.path.join(AQUI, 'edicoes')
HIST, OP = [], {'atual': None}
MAX_OP, MAX_HIST = 256 << 20, 768 << 20


class _Efeito:
    '''Which tensor types the engine obeys, measured on the loaded model (Effect test tab). Never the measurement of another model.'''
    def get(self, familia, padrao=None):
        return model_tabs._fe_tabela().get(familia, padrao)


EFEITO = _Efeito()


def _gancho(end, n):
    """Before each GPU write, saves the old bytes for Undo."""
    if SES.get('saiu') is not None:
        pv.fim(f'The chosen engine (pid {SES["saiu"]}) has exited. The panel now shows another engine: '
               'choose the engine again before editing. Nothing was written.')
    op = OP['atual']
    if op is None:
        return
    if op['estourou']:
        op['ends'].append(end)                       # without the bytes, but with the location: if it breaks midway, the tensor can still be marked
        return
    if op['bytes'] + n > MAX_OP:
        op['ends'] = [e for e, _ in op['partes']] + [end]
        op['estourou'], op['partes'] = True, []
        return
    op['partes'].append((end, SES['s'].mem.ler(end, n)))
    op['bytes'] += n


def _descreve(nome, q):
    t = q.get('t', '')
    if nome == 'por':
        return f'cell [{q.get("coluna")},{q.get("linha")},{q.get("bloco", 0)}] = {q.get("valor")} in {t}'
    if nome == 'op':
        return f'{q.get("op")} {q.get("v")} on {q.get("alcance")} of {t}'
    if nome == 'direcao':
        return f'direction {q.get("arquivo")} strength {q.get("forca")}'
    if nome == 'restaurar':
        return f'restore {t}'
    if nome == 'copiar':
        return f'copy block {q.get("bloco_o")} -> {q.get("bloco_d")} in {t}'
    if nome == 'conceito':
        return f'concept {q.get("nome")} ({q.get("grupo", "conceito")}) at {q.get("forca")}'
    if nome == 'carregar':
        return f'load edit {q.get("nome")}'
    return nome


def _pedido(s, nome, q):
    """The scope the operation declares, in tensor rows, for the write check. None = cannot tell."""
    try:
        alvo = q.get('destino') or q.get('t')
        if nome not in ('por', 'op', 'linha_vetor') or alvo not in s.tensores:
            return {'tensor': alvo if nome in ('copiar',) and alvo in s.tensores else None, 'linhas': None}
        t = s.tensores[alvo]
        d = t['dims'] + [1] * (3 - len(t['dims']))
        if nome == 'por':
            return {'tensor': alvo, 'linhas': _trecho(t, int(q['linha']), int(q.get('bloco', 0)))}
        if nome == 'linha_vetor':
            itens = q.get('itens') or [{'linha': q['linha']}]
            return {'tensor': alvo, 'linhas': pv._junta([], [x for it in itens for x in _trecho(t, int(it['linha']), int(it.get('bloco', 0)))])}
        alcance = q.get('alcance', 'linha')
        if alcance == 'linha':
            return {'tensor': alvo, 'linhas': _trecho(t, int(q['linha']), int(q.get('bloco', 0)))}
        if alcance == 'bloco':
            return {'tensor': alvo, 'linhas': _trecho(t, None, int(q.get('bloco', 0)))}
        if alcance == 'tensor':
            return {'tensor': alvo, 'linhas': [[0, t['n'] // d[0]]]}
        if alcance == 'regiao':
            _, _, _, l0, l1, bloco = _regiao(t, q)
            return {'tensor': alvo, 'linhas': [[d[1] * bloco + l0, d[1] * bloco + l1]]}
        if alcance == 'achados' and BUSCA.get('t') == alvo and BUSCA.get('idx') is not None:
            return {'tensor': alvo, 'linhas': pv.trechos(BUSCA['idx'] // d[0])}
    except (KeyError, ValueError, TypeError, SystemExit):
        pass
    return None


def a_conferir_escrita(s, q):
    """Read only. "I asked to edit one row: what really changed?" By default the last operation in the history (n=0); n=1 is the one before.
    Compares the bytes saved before the operation with the memory now: check right after it, before another edit in the same place."""
    n = int(q.get('n', 0))
    if not 0 <= n < len(HIST):
        pv.fim('There is no operation in the history to check.' if not HIST else f'The history has {len(HIST)} operations: n goes from 0 to {len(HIST) - 1}.')
    op = HIST[len(HIST) - 1 - n]
    base = {'operacao': op['desc'], 'hora': op['hora'], 'depois_dela': n}
    if op['estourou']:
        return dict(base, veredito='sem bytes guardados', aviso='the operation touched more than 256 MB and did not keep the previous bytes: use the comparison with the disk')
    return dict(base, **pv.conferir_escrita(s, op['partes'], op.get('pedido')))


def _com_conferencia(s, nome, o, r):
    """The response to an Editor edit already carries what really changed against what was asked. Never makes the edit fail."""
    if nome not in ('por', 'op', 'linha_vetor') or not isinstance(r, dict):
        return r
    try:
        if not o.mexeu:
            c = {'veredito': 'nada mudou', 'pedido': None, 'tensores': []}
        elif o.op['estourou'] or o.op['bytes'] > (64 << 20):
            c = {'veredito': 'nao conferido', 'aviso': 'operation larger than 64 MB: check it with the conferir_escrita route'}
        else:
            c = pv.conferir_escrita(s, o.op['partes'], o.op.get('pedido'))
    except (Exception, SystemExit) as e:
        c = {'veredito': 'nao conferido', 'aviso': f'{type(e).__name__}: {getattr(e, "msg", e)}'[:200]}
    return dict(r, conferencia=c)


class Operacao:
    def __init__(self, s, nome, q):
        self.s, self.desc, self.peca = s, _descreve(nome, q), q.get('destino') or q.get('t')
        self.pedido = _pedido(s, nome, q)                 # taken before the operation starts (the search may change later)

    def __enter__(self):
        OP['atual'] = {'desc': self.desc, 'partes': [], 'ends': [], 'bytes': 0, 'estourou': False, 'hora': time.strftime('%H:%M:%S'), 'posse': copy.deepcopy(pv.livro(self.s)),
                       'pedido': self.pedido}

    def _interrompida(self, op):
        """Broke after writing: a tensor left different from the disk is now listed as edited, so Undo and Restore can reach it."""
        op['desc'] += ' (interrompida)'
        s, pecas = self.s, []
        try:
            ini = sorted((e, n) for n, e in s.ende.items())
            for n in sorted({_tensor_do_endereco(s, e, ini) for e in op['ends'] + [e for e, _ in op['partes']]} - {None}):
                if pv.difere(s, n):
                    s.marcar(n, 'interrompida: ' + self.desc)
                    pv.aparar(s, 'Editor', n)
                    pecas.append(n)
        except (Exception, SystemExit) as e:          # the engine exited midway: the error that counts is the one from the operation
            pecas.append(f'not checked ({type(e).__name__})')
        _diario(evento='operacao interrompida', operacao=self.desc, pecas=pecas)

    def __exit__(self, tipo, *_):
        op, OP['atual'] = OP['atual'], None
        mexeu = bool(op['partes'] or op['estourou'])
        self.op, self.mexeu = op, mexeu
        if tipo is not None and mexeu:
            self._interrompida(op)
        op.pop('ends')
        if tipo is not None and pv.de(self.s, 'Editor', self.peca):
            pv.aparar(self.s, 'Editor', self.peca)            # refused halfway: a row that never got to change does not stay taken
        if mexeu:                                             # also the one that broke midway: without this, what was already written could not be undone
            # row that belonged to another tab and still does: the operation did not touch it, it only came along in the copy; undo does not bring it back
            depois = pv.livro(self.s)
            op['alheio'] = {n: {a: copy.deepcopy(pv._comum(tr, depois.get(n, {}).get(a, []))) for a, tr in d.items() if a != 'Editor'} for n, d in op['posse'].items()}
            HIST.append(op)
            while len(HIST) > 40 or sum(o['bytes'] for o in HIST) > MAX_HIST:
                HIST.pop(0)
        return False


def _tensor_do_endereco(s, end, ini=None):
    ini = ini or sorted((e, n) for n, e in s.ende.items())
    i = bisect.bisect_right(ini, (end, '\uffff')) - 1
    if i >= 0 and end < ini[i][0] + s.tensores[ini[i][1]]['bytes']:
        return ini[i][1]
    return None


def _fora_dos_outros(s, nome, ini, n, donos, livre=None):
    """Parts of [ini, ini+n) of the tensor that are not on a row taken by another tab after the operation: undo does not write over it.
    (a single-cell operation keeps up to 32 million values around it, not just the cell)"""
    livre = [[ini, ini + n]] if livre is None else livre
    for aba, tr in donos.items():
        if aba != 'Editor':
            livre = pv._menos(livre, pv.em_bytes(s, nome, tr))
    return livre


def _trecho(t, linha=None, bloco=None):
    ini, n = pv.faixa(t, linha, bloco)
    return [[ini // t['dims'][0], (ini + n) // t['dims'][0]]]


def a_desfazer(s, q):
    if not HIST:
        pv.fim('Nothing to undo.')
    op = HIST[-1]                                # only leaves the history after being put back and saved: if it fails midway, it can be repeated
    if op['estourou']:
        HIST.pop()
        pv.fim(f'"{op["desc"]}" touched more than 256 MB and keeps no undo. Use Restore.')
    nomes, donos = set(), pv.livro(s)
    partes = list(reversed(op['partes']))
    for k, (end, velho) in enumerate(partes):
        try:
            n = _tensor_do_endereco(s, end)
            if not n:
                s.mem.gravar(end, velho)
                continue
            nomes.add(n)
            livre = _fora_dos_outros(s, n, end - s.ende[n], len(velho), op['alheio'].get(n, {}))
            for a, b in _fora_dos_outros(s, n, end - s.ende[n], len(velho), donos.get(n, {}), livre):
                s.mem.gravar(s.ende[n] + a, velho[a - (end - s.ende[n]):b - (end - s.ende[n])])
        except OSError as e:                     # putting the old bytes back again does no harm: the entry stays whole so it can be repeated
            op['falta'] = len(partes) - k
            pv.fim(f'The undo of "{op["desc"]}" stopped at a write failure ({type(e).__name__}): {op["falta"]} of {len(partes)} '
                   'chunks are missing. The operation stays in the history: repeat the Undo.')
    for n in nomes:
        if pv.difere(s, n) == 0:
            s.est['editados'].pop(n, None)
        else:
            s.est['editados'].setdefault(n, []).append(time.strftime('%d/%m %H:%M:%S ') + 'undone: ' + op['desc'])
            alheio = op['alheio'].get(n, {})
            pv.repor(s, n, {a: tr for a, tr in ((a, pv._menos(tr, alheio.get(a, []))) for a, tr in op['posse'].get(n, {}).items()) if tr})
    pv.livro(s)
    s.salvar()
    op.pop('falta', None)
    HIST[:] = [o for o in HIST if o is not op]
    return {'desfeito': op['desc'], 'tensores': len(nomes)}


def _regiao(t, q):
    d = t['dims'] + [1] * (3 - len(t['dims']))
    c0, c1 = max(0, int(q.get('c0', 0))), min(d[0], int(q.get('c1', d[0])))
    l0, l1 = max(0, int(q.get('l0', 0))), min(d[1], int(q.get('l1', d[1])))
    bloco = int(q.get('bloco', 0))
    if not (c0 < c1 and l0 < l1 and 0 <= bloco < d[2]):
        pv.fim('empty region or block out of range')
    return d, c0, c1, l0, l1, bloco


def a_imagem(s, q):
    """Matrix (or part of it) reduced to an image: each pixel keeps the largest-magnitude value of its area."""
    nome = q['t']
    t, _ = s.tensor(nome)
    d, c0, c1, l0, l1, bloco = _regiao(t, q)
    diff = q.get('modo') == 'diff'
    forca = q.get('modo') == 'forca'
    W, H = min(int(q.get('w', 640)), c1 - c0), min(int(q.get('h', 320)), l1 - l0)
    xs = (np.arange(W) * (c1 - c0) // W).astype(np.int64)
    ys = (np.arange(H + 1) * (l1 - l0) // H).astype(np.int64)
    base = d[0] * d[1] * bloco
    amostra = (l1 - l0) * d[0] > (48 << 20)     # too large: one row per pixel instead of scanning everything
    saida = np.zeros((H, W), np.float32)
    i = 0
    while i < H:
        j = i + 1
        if not amostra:
            while j < H and (ys[j + 1] - ys[i]) * d[0] <= (4 << 20):
                j += 1
        r0, r1 = l0 + int(ys[i]), l0 + (int(ys[i]) + 1 if amostra else int(ys[j]))
        x = pv.ler_faixa(s, nome, base + r0 * d[0], (r1 - r0) * d[0])
        if diff:
            x = x - pv.ler_disco(t, base + r0 * d[0], (r1 - r0) * d[0])
        x = x.reshape(-1, d[0])[:, c0:c1]
        if forca:
            a = np.add.reduceat(x.astype(np.float64) ** 2, xs, axis=1) / np.diff(np.r_[xs, c1 - c0])
            if not amostra:
                loc = ys[i:j] - ys[i]
                a = np.add.reduceat(a, loc, axis=0) / np.diff(np.r_[loc, ys[j] - ys[i]])[:, None]
            saida[i:j] = np.sqrt(a)
            i = j
            continue
        a, b = np.maximum.reduceat(x, xs, axis=1), np.minimum.reduceat(x, xs, axis=1)
        if not amostra:
            loc = ys[i:j] - ys[i]
            a, b = np.maximum.reduceat(a, loc, axis=0), np.minimum.reduceat(b, loc, axis=0)
        saida[i:j] = np.where(a >= -b, a, b)
        i = j
    topo = float(np.abs(saida).max()) or 1.0
    esc = float(np.percentile(np.abs(saida), 99.5)) or topo   # one outlier does not darken the rest
    return {'nome': nome, 'tipo': t['tipo'], 'dims': d, 'bloco': bloco, 'c0': c0, 'c1': c1, 'l0': l0, 'l1': l1, 'w': W, 'h': H,
            'escala': topo, 'modo': 'diff' if diff else ('forca' if forca else 'valor'), 'amostra': bool(amostra),
            'dados': base64.b64encode(np.round(np.clip(saida / esc, -1, 1) * 127).astype(np.int8).tobytes()).decode()}


def a_estat(s, q):
    """Statistics of one tensor block (read-only)."""
    nome = q['t']
    t, _ = s.tensor(nome)
    d = t['dims'] + [1] * (3 - len(t['dims']))
    bloco = int(q.get('bloco', 0))
    if not 0 <= bloco < d[2]:
        pv.fim(f'block out of range (0 to {d[2] - 1})')
    linhas = min(d[1], max(1, (32 << 20) // d[0]))
    base, n = d[0] * d[1] * bloco, d[0] * linhas
    x = pv.ler_faixa(s, nome, base, n)
    dif = int((x != pv.ler_disco(t, base, n)).sum())
    top = np.argpartition(np.abs(x), -8)[-8:] if n > 8 else np.arange(n)
    top = top[np.argsort(-np.abs(x[top]))]
    return {'nome': nome, 'tipo': t['tipo'], 'dims': d, 'bloco': bloco, 'n': n, 'parcial': linhas < d[1],
            'min': float(x.min()), 'max': float(x.max()), 'media': float(x.mean()), 'desvio': float(x.std()),
            'norma': float(np.sqrt((x.astype(np.float64) ** 2).sum())), 'zeros': float((x == 0).mean()),
            'percentis': [float(v) for v in np.percentile(x, [1, 25, 50, 75, 99])],
            'maiores': [[int(i // d[0]), int(i % d[0]), float(x[i])] for i in top], 'diferentes': dif}


def a_copiar(s, q):
    destino = q.get('destino') or q['t']
    pv.tomar(s, 'Editor', destino, _trecho(s.tensor(destino)[0], None, int(q['bloco_d'])))
    tam = pv.copiar_bloco(s, q['t'], int(q['bloco_o']), destino, int(q['bloco_d']))
    s.marcar(destino, f'block {q["bloco_d"]} received block {q["bloco_o"]} of {q["t"]}')
    return {'bytes': tam}


def _arq_edicao(nome):
    limpo = re.sub(r'[^\w\-]+', '_', nome.strip())[:60]
    if not limpo:
        pv.fim('give the edit a name')
    return os.path.join(EDICOES, limpo + '.pvz')


def a_edicoes(s, q):
    os.makedirs(EDICOES, exist_ok=True)
    saida = []
    for c in sorted(glob.glob(EDICOES + '/*.pvz'), key=os.path.getmtime, reverse=True):
        try:
            with zipfile.ZipFile(c) as z:
                m = json.loads(z.read('manifesto.json'))
            saida.append({'nome': os.path.basename(c)[:-4], 'tensores': len(m['tensores']), 'mb': round(os.path.getsize(c) / 2**20, 1),
                          'criado': m['criado'], 'modelo': m['modelo'], 'serve': m['modelo'] == os.path.basename(s.modelo)})
        except Exception:
            pass
    return {'edicoes': saida}


def a_salvar(s, q):
    """Saves what differs from disk (per tensor: memory XOR disk, compressed). The GGUF is not touched."""
    if not s.est['editados']:
        pv.fim('Nothing edited to save.')
    os.makedirs(EDICOES, exist_ok=True)
    arq = _arq_edicao(q['nome'])
    man = {'modelo': os.path.basename(s.modelo), 'criado': time.strftime('%d/%m/%Y %H:%M'), 'tensores': []}
    with zipfile.ZipFile(arq + '.tmp', 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
        for i, (nome, notas) in enumerate(s.est['editados'].items()):
            t, end = s.tensor(nome)
            comp = zlib.compressobj(1)
            with z.open(f't{i}', 'w', force_zip64=True) as saida, open(t['arq'], 'rb') as f:
                f.seek(t['pos'])
                for p0 in range(0, t['bytes'], 32 << 20):
                    n = min(32 << 20, t['bytes'] - p0)
                    x = np.bitwise_xor(np.frombuffer(s.mem.ler(end + p0, n), 'u1'), np.frombuffer(f.read(n), 'u1'))
                    saida.write(comp.compress(x.tobytes()))
                saida.write(comp.flush())
            man['tensores'].append({'nome': nome, 'bytes': t['bytes'], 'tipo': t['tipo'], 'arquivo': f't{i}', 'notas': notas[-3:]})
        z.writestr('manifesto.json', json.dumps(man))
    os.replace(arq + '.tmp', arq)
    return {'nome': os.path.basename(arq)[:-4], 'tensores': len(man['tensores']), 'mb': round(os.path.getsize(arq) / 2**20, 1)}


def _xor_guardado(z, e):
    """(position, memory XOR disk bytes) of the tensor stored in the edit, in chunks."""
    dec, p0 = zlib.decompressobj(), 0
    with z.open(e['arquivo']) as ent:
        while p0 < e['bytes'] and not dec.eof:
            bruto = dec.unconsumed_tail or ent.read(8 << 20)
            if not bruto:
                break
            x = dec.decompress(bruto, 64 << 20)
            if x:
                yield p0, np.frombuffer(x, 'u1')
            p0 += len(x)


def a_carregar(s, q):
    arq = _arq_edicao(q['nome'])
    if not os.path.exists(arq):
        pv.fim('edit not found')
    with zipfile.ZipFile(arq) as z:
        man = json.loads(z.read('manifesto.json'))
        if man['modelo'] != os.path.basename(s.modelo):
            pv.fim(f'This edit belongs to model {man["modelo"]}, not to the loaded one.')
        _base_da_edicao(s, arq, man)
        vazias = tabs.vazias(s)         # skeleton engine: the edit is the difference from the weights, and these parts have no weights
        puladas = sum(e['nome'] in vazias for e in man['tensores'])
        man['tensores'] = [e for e in man['tensores'] if e['nome'] not in vazias]
        for e in man['tensores']:
            t, end = s.tensor(e['nome'])
            if t['bytes'] != e['bytes']:
                pv.fim(f'{e["nome"]} changed size; edit does not fit')
            lb = pv._linha(s, e['nome'])
            e['linhas'] = pv.trechos(np.concatenate([np.zeros(0, np.int64), *(pv.nao_zero(x, p, lb) for p, x in _xor_guardado(z, e))])) if lb else None
            pv.exigir(s, 'Editor', e['nome'], e['linhas'])                  # only the rows the edit really changes
        for e in man['tensores']:
            t, end = s.tensor(e['nome'])
            pv.tomar(s, 'Editor', e['nome'], e['linhas'])
            donos = dict(pv.livro(s).get(e['nome'], {}))
            for p0, x in _xor_guardado(z, e):
                novo = (x ^ np.frombuffer(pv.amostra_disco(t, p0, len(x)), 'u1')).tobytes()
                for a, b in _fora_dos_outros(s, e['nome'], p0, len(novo), donos):         # the rest of the tensor goes back to disk, except what belongs to another tab
                    s.mem.gravar(end + a, novo[a - p0:b - p0])
            s.marcar(e['nome'], f'edit loaded: {q["nome"]}')
            pv.aparar(s, 'Editor', e['nome'])
    return dict({'tensores': len(man['tensores'])}, **({'puladas': puladas} if puladas else {}))


# ---------- export to the GGUF ----------
COPIAS = os.path.abspath(os.environ.get('PESOS_EXPORTS') or os.path.join(AQUI, 'exports'))      # one folder per exported copy
EXP_FICHA = 'export.json'
EXP_FOLGA = 10 << 30                                 # space that must be left on the disk after the copy
EXP_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': '', 'feito': None}
EXP_VEZ = threading.Lock()


def _exp_passo(passo, pct=0):
    EXP_JOB.update(passo=passo, pct=round(pct, 1))


def _exp_json(arq, dado):
    with open(arq + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(dado, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(arq + '.tmp', arq)


def _exp_le(arq, padrao):
    try:
        return json.load(open(arq, encoding='utf-8'))
    except (OSError, ValueError):
        return padrao


def _exp_dono(*caminhos):
    """The panel runs as root; the copy belongs to the owner of the folder above."""
    st = os.stat(os.path.dirname(COPIAS))
    for c in caminhos:
        if hasattr(os, 'chown'):
            os.chown(c, st.st_uid, st.st_gid)


def _exp_arquivos(s):
    """The files of the loaded model, as the engine sees them."""
    arqs = pv.arquivos_do_modelo(s.pid, s.modelo)
    if tabs._esq(s) or {t['arq'] for t in s.tensores.values()} - set(arqs):
        pv.fim('The loaded model is a skeleton: not all of its weights are in its own files. Load the whole model to export.')
    return arqs


def _exp_gravavel(arq):
    """The path through which this file can be written, or None. The container may see as read-only what is writable from outside."""
    fora = re.sub(r'^/proc/\d+/root(?=/)', '', arq)
    for c in dict.fromkeys((arq, fora)):
        try:
            if os.path.samefile(c, arq) and os.access(c, os.W_OK):
                return c
        except OSError:
            pass
    return None


def _exp_copias(s):
    """The copies already exported from this model."""
    sai = []
    for c in sorted(glob.glob(glob.escape(COPIAS) + '/*/' + EXP_FICHA)):
        f = _exp_le(c, {})
        if f.get('modelo') == os.path.basename(s.modelo):
            sai.append({'nome': os.path.basename(os.path.dirname(c)), 'quando': f['quando'], 'tensores': len(f['tensores']), 'incompleta': bool(f.get('incompleta'))})
    return sai


def a_exportar_estado(_, q):
    r = {'job': dict(EXP_JOB), 'pasta': COPIAS}
    if q.get('so_job'):
        return r
    with TRAVA:
        s = sessao()
        r.update(modelo=os.path.basename(s.modelo), editados=len(s.est['editados']), copias=_exp_copias(s), ocupado=pv.ocupado())
        try:
            arqs = _exp_arquivos(s)
            r['gb'] = round(sum(os.path.getsize(a) for a in arqs) / 2**30, 1)
            r['gravavel'] = all(_exp_gravavel(a) for a in arqs)
        except SystemExit as e:
            r['impede'] = getattr(e, 'msg', 'error')
    p = COPIAS
    while not os.path.isdir(p):                      # not created yet: the disk it will be created on
        p = os.path.dirname(p)
    r['livre_gb'] = round(shutil.disk_usage(p).free / 2**30, 1)
    return r


def _exp_mudados(s):
    """The tensors that really differ from the disk (marked as edited but equal to the disk does not count)."""
    pv.exigir_livre()                                # in the middle of another tab's test the memory holds its edit, not the user's
    ns = [n for n in s.est['editados'] if pv.difere(s, n)]
    return ns or pv.fim('Nothing edited to export: the model in memory is the same as the file.')


def _exp_confere(somas):
    """{(file, pos, bytes, tensor): checksum}: reads back from the disk and compares."""
    for (arq, pos, n, nome), c in somas.items():
        if pv.crc_arquivo(arq, pos, n) != c:
            pv.fim(f'{nome}: what is on the disk does not match what was written.')


def _exp_escreve(s, nomes, destino):
    """Writes each tensor to its target file ({source file: target}), only at its own position. Returns the checksums."""
    somas, total, feito = {}, sum(s.tensores[n]['bytes'] for n in nomes) or 1, 0
    for arq in sorted({s.tensores[n]['arq'] for n in nomes}):
        with open(destino[arq], 'r+b') as f:
            for n in [n for n in nomes if s.tensores[n]['arq'] == arq]:
                t = s.tensores[n]
                somas[(destino[arq], t['pos'], t['bytes'], n)] = pv.exportar_tensor(s, n, f)
                feito += t['bytes']
                _exp_passo('writing the edited tensors', 100 * feito / total)
            f.flush()
            os.fsync(f.fileno())
    return somas


def _exp_nova(nome):
    final = os.path.join(COPIAS, nome)
    parcial = final + '.parcial'
    abertos = []
    if os.path.exists(final):
        pv.fim(f'There is already a copy called {nome}. Choose another name, or choose that copy to update it.')
    novo = not os.path.isdir(COPIAS)
    os.makedirs(COPIAS, exist_ok=True)
    if novo:
        _exp_dono(COPIAS)
    shutil.rmtree(parcial, True)                     # left over from an interrupted copy
    try:
        with TRAVA:                                  # the edit leaves the memory at a single moment; the rest of the file is copied later, without holding the panel
            s = sessao()
            arqs, nomes = _exp_arquivos(s), _exp_mudados(s)
            tams = {a: os.path.getsize(a) for a in arqs}
            falta = sum(tams.values()) + EXP_FOLGA - shutil.disk_usage(COPIAS).free
            if falta > 0:
                pv.fim(f'Not enough disk space: the copy takes {sum(tams.values()) / 2**30:.1f} GB and needs another {falta / 2**30:.1f} GB free.')
            if not all(pv.mesmo_formato(s, a, a) for a in arqs):
                pv.fim('The model file changed after it was loaded. Reload the model before exporting.')
            os.makedirs(parcial)
            destino = {a: os.path.join(parcial, re.sub(r'^.*?((-\d{5}-of-\d{5})?\.gguf)$', lambda m: nome + m[1], os.path.basename(a))) for a in arqs}
            for a in arqs:
                abertos.append((a, open(a, 'rb')))   # opened now: if the engine exits midway, the copy goes on
                with open(destino[a], 'wb') as f:
                    f.truncate(tams[a])
            somas = _exp_escreve(s, nomes, destino)
            pulos = {a: [(s.tensores[n]['pos'], s.tensores[n]['pos'] + s.tensores[n]['bytes']) for n in nomes if s.tensores[n]['arq'] == a] for a in arqs}
            ficha = {'modelo': os.path.basename(s.modelo), 'quando': time.strftime('%d/%m/%Y %H:%M'), 'tensores': sorted(nomes)}
        total, feito = sum(tams.values()), sum(f - i for ps in pulos.values() for i, f in ps)

        def andou(n):
            nonlocal feito
            feito += n
            _exp_passo('copying the rest of the model', 100 * feito / total)
        for a, ent in abertos:
            with open(destino[a], 'r+b') as sai:
                pv.copiar_em_volta(ent, sai, tams[a], pulos[a], andou)
        _exp_passo('checking the disk', 100)
        _exp_confere(somas)
        _exp_json(os.path.join(parcial, EXP_FICHA), ficha)
        _exp_dono(parcial, *glob.glob(glob.escape(parcial) + '/*'))
        os.rename(parcial, final)
    except BaseException:
        shutil.rmtree(parcial, True)
        raise
    finally:
        for _, f in abertos:
            f.close()
    return {'arquivo': os.path.join(final, os.path.basename(destino[arqs[0]])), 'tensores': len(nomes)}


def _exp_atualiza(nome):
    """The copy becomes equal to the model in memory: the current edits go in, and anything else it had goes back to the original."""
    pasta = os.path.join(COPIAS, nome)
    with TRAVA:
        s = sessao()
        if nome not in [c['nome'] for c in _exp_copias(s)]:
            pv.fim('This copy is not from the loaded model, or no longer exists.')
        arqs, nomes, ficha = _exp_arquivos(s), _exp_mudados(s), _exp_le(os.path.join(pasta, EXP_FICHA), {})
        destino = {a: os.path.join(pasta, re.sub(r'^.*?((-\d{5}-of-\d{5})?\.gguf)$', lambda m: nome + m[1], os.path.basename(a))) for a in arqs}
        for a, d in destino.items():
            if not os.path.exists(d) or not pv.mesmo_formato(s, a, d):
                pv.fim(f'{os.path.basename(d)} does not have the same layout as the loaded model. Nothing was written.')
        todos = sorted(set(nomes) | set(ficha['tensores']))
        _exp_json(os.path.join(pasta, EXP_FICHA), dict(ficha, tensores=todos, incompleta=True))      # if it stops midway, the next time writes them all again
        somas = _exp_escreve(s, todos, destino)      # a tensor that is not edited is equal to the original in memory
    _exp_passo('checking the disk', 100)
    _exp_confere(somas)
    _exp_json(os.path.join(pasta, EXP_FICHA), {'modelo': ficha['modelo'], 'quando': time.strftime('%d/%m/%Y %H:%M'), 'tensores': sorted(nomes)})
    _exp_dono(os.path.join(pasta, EXP_FICHA))
    return {'arquivo': destino[arqs[0]], 'tensores': len(nomes)}


def _exp_no_modelo():
    """Writes into the file of the loaded model itself. What it had is kept as a saved edit, to go back."""
    with TRAVA:
        s = sessao()
        arqs, nomes = _exp_arquivos(s), _exp_mudados(s)
        destino = {a: _exp_gravavel(a) for a in arqs}
        if not all(destino.values()):
            pv.fim('The file of the loaded model is read-only here. Export to a new copy.')
        if not all(pv.mesmo_formato(s, a, a) for a in arqs):
            pv.fim('The model file changed after it was loaded. Reload the model before exporting.')
        _exp_passo('keeping what the file had')
        volta = a_salvar(s, {'nome': 'before-export-' + time.strftime('%Y%m%d-%H%M%S')})['nome']  # memory XOR disk: works both ways
        arq_volta = _arq_edicao(volta)
        with open(arq_volta, 'rb+') as f:
            os.fsync(f.fileno())
        livro = os.path.join(EDICOES, 'written.json')
        antes = {n: pv.crc_arquivo(s.tensores[n]['arq'], s.tensores[n]['pos'], s.tensores[n]['bytes']) for n in nomes}
        anteriores = _exp_le(livro, [])
        _exp_json(livro, [*anteriores, {'modelo': os.path.basename(s.modelo), 'quando': time.time(), 'antes': antes}])
        try:
            _exp_confere(_exp_escreve(s, nomes, destino))
        except BaseException:
            _exp_passo('failed: putting back what the file had')
            with zipfile.ZipFile(arq_volta) as z:
                for e in json.loads(z.read('manifesto.json'))['tensores']:
                    t, end = s.tensor(e['nome'])
                    with open(destino[t['arq']], 'r+b') as f:
                        for p0, x in _xor_guardado(z, e):
                            f.seek(t['pos'] + p0)
                            f.write((x ^ np.frombuffer(s.mem.ler(end + p0, len(x)), 'u1')).tobytes())
                        f.flush()
                        os.fsync(f.fileno())
            _exp_confere({(destino[s.tensores[n]['arq']], s.tensores[n]['pos'], s.tensores[n]['bytes'], n): c for n, c in antes.items()})
            _exp_json(livro, anteriores)
            os.remove(arq_volta)
            raise
        agora = time.time() + 1
        os.utime(arq_volta, (agora, agora))          # this edit starts from the file as written (see _base_da_edicao)
        ficha = os.path.join(os.path.dirname(destino[arqs[0]]), EXP_FICHA)
        if os.path.exists(ficha):                    # the loaded model is an exported copy: it now has these tensors too
            d = _exp_le(ficha, {})
            _exp_json(ficha, dict(d, quando=time.strftime('%d/%m/%Y %H:%M'), tensores=sorted(set(d.get('tensores', [])) | set(nomes))))
        a_restaurar(s, {'t': 'tudo'})                # memory and disk are already equal: only the edited marks go away
        HIST.clear()
    return {'arquivo': destino[arqs[0]], 'tensores': len(nomes), 'volta': volta}


def _base_da_edicao(s, arq, man):
    """A saved edit is the difference from the model file. If the file received an export after it, the sum would give wrong weights: refuse."""
    ed = os.path.getmtime(arq)
    gs = [g for g in _exp_le(os.path.join(EDICOES, 'written.json'), []) if g['modelo'] == os.path.basename(s.modelo) and g['quando'] >= ed]
    for e in man['tensores']:
        g = next((g for g in gs if e['nome'] in g['antes']), None)
        if g and e['nome'] in s.tensores:
            t = s.tensores[e['nome']]
            if pv.crc_arquivo(t['arq'], t['pos'], t['bytes']) != g['antes'][e['nome']]:
                pv.fim('This edit was saved before another edit was written into the model file, and no longer fits it. Nothing was changed.')


def a_exportar(_, q):
    """modo: nova (a whole copy, with a name), copia (only the changed tensors, in a copy that already exists) or modelo (the loaded file itself)."""
    modo, nome = q.get('modo'), re.sub(r'[^\w\-]+', '-', str(q.get('nome') or '').strip()).strip('-')[:60]
    if modo not in ('nova', 'copia', 'modelo'):
        pv.fim('Choose where to export to.')
    if modo != 'modelo' and not nome:
        pv.fim('Give the copy a name.')
    faz = {'nova': lambda: _exp_nova(nome), 'copia': lambda: _exp_atualiza(nome), 'modelo': _exp_no_modelo}[modo]
    if not EXP_VEZ.acquire(blocking=False):
        pv.fim('An export is already running.')
    EXP_JOB.update(rodando=True, passo='starting', pct=0, erro='', fim='', feito=None)

    def roda():
        try:
            r = faz()
            p = _exp_le(tabs.persistent_edits_ARQ, {})
            r['injecao'] = bool(p.get('ligada') and any((p.get('itens') or {}).values()))
            EXP_JOB.update(feito=dict(r, modo=modo), fim=time.strftime('%H:%M:%S'))
            _diario(evento='exportar', modo=modo, **r)
        except (Exception, SystemExit) as e:
            EXP_JOB['erro'] = pv._erro(e)
        finally:
            EXP_JOB['rodando'] = False
            EXP_VEZ.release()
    threading.Thread(target=roda, daemon=True).start()
    return {'ok': True}


def a_apagar_edicao(s, q):
    arq = _arq_edicao(q['nome'])
    if os.path.exists(arq):
        os.remove(arq)
    return {'ok': True}

MOSTRA = 400


def sessao():
    try:
        pid, modelo, inicio = pv.achar_processo(SES.get('pid'))
    except (OSError, SystemExit):
        if SES.get('pid') is None:
            raise
        SES['saiu'] = SES['pid']     # the chosen process exited: fall back to the main one
        SES['pid'] = None
        pid, modelo, inicio = pv.achar_processo()
    s = SES['s']
    if (s is None or s.pid != pid or s.inicio != inicio
            or (s.est.get('carregando') and time.time() - SES.get('mapa', 0) > 3)):   # map taken while the model was loading: redo it until the engine answers
        SES['mapa'] = time.time()
        s = pv.Sessao(pid, escrever=True)
        s.mem.ao_gravar = _gancho
        tabs.ajustar(s)             # skeleton engine: the original of the parts already pulled is the real GGUF
        SES['s'] = s
        BUSCA.clear()
        HIST.clear()
    return s


def pos(t, i):
    d = t['dims'] + [1] * (3 - len(t['dims']))
    return {'coluna': int(i % d[0]), 'linha': int(i // d[0] % d[1]), 'bloco': int(i // (d[0] * d[1]))}


def _repack(s):
    """llama.cpp on CPU repacks Q4_K weights into its own copy (measured): editing the original does not change the answer."""
    if s.motor != 'llama' or pv.mapas_gpu(s.pid):
        return False
    return '--no-repack' not in pv._args(s.pid) and '-nr' not in pv._args(s.pid)


def a_processos(s, q):
    return {'lista': pv.listar_processos(), 'atual': s.pid}


def a_processo(s, q):
    SES['pid'], SES['s'] = int(q['pid']), None
    SES.pop('saiu', None)
    n = sessao()
    return {'pid': n.pid, 'achados': len(n.ende)}


def a_tornar_editavel(s, q):
    n = pv.tornar_editavel(s.pid)
    SES['s'] = None
    return {'mapas': n}


def _efeito(s):
    """For pv.capacidades: what has already been measured about whether editing this tensor changes the answer."""
    if s.motor != 'gufo':
        return None
    return lambda nome, t: {True: 'medido', False: 'sem efeito'}.get(EFEITO.get(re.sub(r'^blk\.\d+\.', '', nome)), 'nao medido')


def a_capacidades(s, q):
    """What this engine, in this model load, allows for each tensor (or only for those in `t`)."""
    cap = pv.capacidades(s, _repack(s), _efeito(s))
    so = q.get('t')
    so = [so] if isinstance(so, str) else so
    if so:
        cap = {n: cap[n] for n in so if n in cap}
    conta = {}
    for c in cap.values():
        chave = (c['backend'] or 'nao achado') + (', escreve' if c['escrever'] else ', so le' if c['ler'] else ', fechado')
        conta[chave] = conta.get(chave, 0) + 1
    return {'motor': s.motor, 'carga': f'{s.pid}:{s.inicio}', 'resumo': conta, 'tensores': cap}


def a_estado(s, q):
    return {'pid': s.pid, 'motor': s.motor, 'porta': s.porta, 'so_leitura': bool(s.mem.proibido), 'repack': _repack(s),
            'carga': f'{s.pid}:{s.inicio}', 'saiu': SES.get('saiu'),
            'modelo': os.path.basename(s.modelo), 'tensores': len(s.tensores), 'achados': len(s.ende),
            'gb': round(sum(s.tensores[n]['bytes'] for n in s.ende) / 2**30, 1),
            'editados': [{'nome': n, 'notas': v} for n, v in s.est['editados'].items()],
            'historico': [{'desc': o['desc'], 'hora': o['hora'], 'desfaz': not o['estourou'], 'mb': round(o['bytes'] / 2**20, 1)} for o in HIST[-15:]]}


def a_tensores(s, q):
    rep = _repack(s)
    cap = pv.capacidades(s, rep, _efeito(s))
    saida = []
    for n, t in s.tensores.items():
        c = cap[n]
        saida.append([n, t['tipo'], t['dims'], t['bytes'], f'{s.ende[n]:X}' if n in s.ende else None,
                      t['tipo'] in pv.EDITAVEIS, t['tipo'] in pv.LEITURA, n in s.est['editados'],
                      EFEITO.get(re.sub(r'^blk\.\d+\.', '', n)) if s.motor == 'gufo' else
                      (False if rep and t['tipo'] == 'Q4_K' and len(t['dims']) == 2 else None),
                      [c['backend'], c['escrever'], c['efeito'], c['motivo']]])
    return {'tensores': saida}


def a_ler(s, q):
    nome = q['t']
    t, end = s.tensor(nome)
    d = t['dims'] + [1] * (3 - len(t['dims']))
    linha, bloco, col, n = int(q.get('linha', 0)), int(q.get('bloco', 0)), int(q.get('col', 0)), int(q.get('n', 128))
    ini, cnt = pv.faixa(t, linha, bloco)
    x = pv.ler_faixa(s, nome, ini, cnt)
    col = max(0, min(col, cnt - 1))
    n = min(n, cnt - col)
    disco = pv.ler_disco(t, ini + col, n)
    return {'nome': nome, 'tipo': t['tipo'], 'dims': d, 'endereco': f'{end:X}', 'editavel': t['tipo'] in pv.EDITAVEIS,
            'linha': linha, 'bloco': bloco, 'col': col, 'largura': cnt,
            'valores': [float(v) for v in x[col:col + n]], 'disco': [float(v) for v in disco],
            'min': float(x.min()), 'max': float(x.max()), 'media': float(x.mean()), 'norma': float(np.linalg.norm(x))}


def a_por(s, q):
    nome = q['t']
    t, _ = s.tensor(nome)
    ini, cnt = pv.faixa(t, int(q['linha']), int(q.get('bloco', 0)))
    coluna = int(q['coluna'])
    if not 0 <= coluna < cnt:
        pv.fim(f'column ranges from 0 to {cnt - 1}')
    i = ini + coluna
    antes = float(pv.ler_faixa(s, nome, i, 1)[0])
    v = float(q['valor'])
    pv.tomar(s, 'Editor', nome, pv.trechos([i // cnt]))
    m = pv.editar_indices(s, nome, [i], lambda x: np.full_like(x, v))
    depois = float(pv.ler_faixa(s, nome, i, 1)[0])
    if m:
        s.marcar(nome, f'cell [{q["coluna"]},{q["linha"]},{q.get("bloco", 0)}] {antes:.6g} -> {depois:.6g}')
    else:
        pv.aparar(s, 'Editor', nome)
    return {'antes': antes, 'depois': depois, 'mudados': m}


def _funcao(op, v, semente=None):
    if op == 'escala':
        return lambda x: x * v
    if op == 'fixar':
        return lambda x: np.full_like(x, v)
    if op == 'somar':
        return lambda x: x + v
    if op == 'ruido':
        rng = np.random.default_rng(semente)             # seed is recorded: the noise can be reproduced
        return lambda x: x + rng.standard_normal(x.shape).astype(np.float32) * v
    pv.fim(f'unknown operation: {op}')


def _relato_antes(s, nome, idx=None, ini=None, n=None):
    """Keeps the numbers before the edit (with the whole blocks around them) to measure what quantization did to the request."""
    t, _ = s.tensor(nome)
    if t['tipo'] in ('F32', 'F16', 'BF16') or t['tipo'] not in pv.LEITURA:
        return None
    e = pv.LEITURA[t['tipo']][0]
    if idx is not None:
        if not len(idx):
            return None
        lo, hi = int(idx.min()), int(idx.max()) + 1
    else:
        lo, hi = int(ini), int(ini + n)
    lo, hi = lo // e * e, -(-hi // e) * e
    if hi - lo > (16 << 20):
        return None
    sel = np.ones(hi - lo, bool)
    if idx is not None:
        sel[:] = False
        sel[np.asarray(idx, np.int64) - lo] = True
    return {'lo': lo, 'n': hi - lo, 'sel': sel, 'bloco': e, 'tipo': t['tipo'], 'x0': np.array(pv.ler_faixa(s, nome, lo, hi - lo), np.float32)}


def _relato_depois(s, nome, r, f):
    if r is None:
        return None
    d = np.array(pv.ler_faixa(s, nome, r['lo'], r['n']), np.float32) - r['x0']
    sel = r['sel']
    nrm = lambda x: float(np.sqrt((x.astype(np.float64) ** 2).sum()))
    saida = {'tipo': r['tipo'], 'bloco': r['bloco'], 'realizado': nrm(d[sel]), 'vizinhos': int((d[~sel] != 0).sum()), 'vizinhos_forca': nrm(d[~sel]),
             'blocos': int((d.reshape(-1, r['bloco']) != 0).any(1).sum())}
    if f is not None:
        quer = f(r['x0'][sel].copy()).astype(np.float32) - r['x0'][sel]
        saida.update(pedido=nrm(quer), sobra=nrm(d[sel] - quer))
    return saida


def a_op(s, q):
    nome, op, v = q['t'], q['op'], float(q.get('v', 0))
    alcance = q.get('alcance', 'linha')
    if alcance not in ('linha', 'bloco', 'tensor', 'achados', 'regiao'):         # before taking ownership or writing: an unknown scope would fall back to the whole tensor
        pv.fim(f'alcance desconhecido: {alcance}. Nothing was written.')
    if op not in ('escala', 'fixar', 'somar', 'ruido'):
        pv.fim(f'unknown operation: {op}. Nothing was written.')
    dada = q.get('semente')
    sem = (int.from_bytes(os.urandom(4), 'little') if dada is None or dada == '' else int(dada)) if op == 'ruido' else None      # seed 0 is a valid seed
    _funcao_ = lambda o, x: _funcao(o, x, sem)
    t0 = time.time()
    if alcance == 'achados':
        if BUSCA.get('t') != nome or BUSCA.get('idx') is None:
            pv.fim('No search has been run on this tensor.')
        pv.tomar(s, 'Editor', nome, pv.trechos(BUSCA['idx'] // s.tensor(nome)[0]['dims'][0]))
        rel = _relato_antes(s, nome, idx=BUSCA['idx'])
        m = pv.editar_indices(s, nome, BUSCA['idx'], _funcao_(op, v))
        onde = f'{len(BUSCA["idx"])} search hits'
    elif alcance == 'regiao':
        t, _ = s.tensor(nome)
        d, c0, c1, l0, l1, bloco = _regiao(t, q)
        if (c1 - c0) * (l1 - l0) > (8 << 20):
            pv.fim('Region has more than 8 million values; use "this block" or "whole tensor".')
        idx = (d[0] * d[1] * bloco + np.arange(l0, l1, dtype=np.int64)[:, None] * d[0] + np.arange(c0, c1, dtype=np.int64)[None, :]).ravel()
        pv.tomar(s, 'Editor', nome, [[d[1] * bloco + l0, d[1] * bloco + l1]])
        rel = _relato_antes(s, nome, idx=idx)
        m = pv.editar_indices(s, nome, idx, _funcao_(op, v))
        onde = f'region rows {l0}-{l1 - 1} columns {c0}-{c1 - 1} block {bloco}'
    else:
        linha = int(q['linha']) if alcance == 'linha' else None
        bloco = int(q.get('bloco', 0)) if alcance in ('linha', 'bloco') else None
        pv.tomar(s, 'Editor', nome, _trecho(s.tensor(nome)[0], linha, bloco))
        rel = _relato_antes(s, nome, None, *pv.faixa(s.tensor(nome)[0], linha, bloco))
        _, _, m = pv.percorrer(s, nome, linha, bloco, _funcao_(op, v))
        onde = {'linha': f'row {linha} block {bloco}', 'bloco': f'block {bloco}', 'tensor': 'whole tensor'}[alcance]
    if m:
        s.marcar(nome, f'{op} {v:g} in {onde}')
    else:
        pv.aparar(s, 'Editor', nome)
    try:
        rel = _relato_depois(s, nome, rel, None if op == 'ruido' else _funcao(op, v))
    except Exception:
        rel = None
    return dict({'mudados': m, 'seg': round(time.time() - t0, 2), 'quant': rel}, **({'semente': sem} if sem is not None else {}))


def _mascara(x, cond, a, b, disco):
    if cond == 'igual':
        return np.abs(x - a) <= max(abs(a) * 2e-3, 1e-7)
    if cond == 'maior':
        return x > a
    if cond == 'menor':
        return x < a
    if cond == 'entre':
        return (x >= a) & (x <= b)
    if cond == 'abs_maior':
        return np.abs(x) > a
    if cond == 'abs_menor':
        return np.abs(x) < a
    if cond == 'mudou':
        return x != disco
    if cond == 'nao_mudou':
        return x == disco
    pv.fim(f'unknown condition: {cond}')


def a_buscar(s, q):
    nome, cond = q['t'], q['cond']
    a, b = float(q.get('a') or 0), float(q.get('b') or 0)
    t, _ = s.tensor(nome)
    antigo = None
    if not q.get('nova', True):
        if BUSCA.get('t') != nome:
            pv.fim('Next search only works on the same tensor as the first one.')
        antigo = BUSCA['idx']
    t0, total, partes, mostra = time.time(), 0, [], []
    for p in range(0, t['n'], pv.PEDACO):
        n = min(pv.PEDACO, t['n'] - p)
        sel = None
        if antigo is not None:
            sel = antigo[(antigo >= p) & (antigo < p + n)] - p
            if not len(sel):
                continue
        x = pv.ler_faixa(s, nome, p, n)
        disco = pv.ler_disco(t, p, n) if cond in ('mudou', 'nao_mudou') else None
        m = _mascara(x, cond, a, b, disco)
        if sel is not None:
            m2 = np.zeros(n, bool)
            m2[sel] = True
            m &= m2
        i = np.flatnonzero(m)
        total += len(i)
        if sum(len(v) for v in partes) < MAX_BUSCA:
            partes.append(i + p)
        for j in i[:MOSTRA - len(mostra)]:
            mostra.append(dict(pos(t, int(j) + p), valor=float(x[j]), i=int(j) + p))
    idx = np.concatenate(partes)[:MAX_BUSCA] if partes else np.zeros(0, np.int64)
    BUSCA.update(t=nome, idx=idx)
    return {'total': total, 'guardados': int(len(idx)), 'mostra': mostra, 'seg': round(time.time() - t0, 2)}


def a_restaurar(s, q):
    nomes = list(s.est['editados']) if q['t'] == 'tudo' else [q['t']]
    for n in nomes:
        pv.posse_restaurar(s, n)
    if q['t'] == 'tudo':
        s.est.pop('conceitos', None)             # only after everything went back: if it stops halfway, the concepts stay on record
        pv.livro(s)
        s.salvar()                               # the saved state is the clean one: reopening the session does not bring old strengths back
    return {'restaurados': len(nomes)}


# ---------- restore check: weights, model output and saved state, each with its own result ----------
RESTAURO = os.path.join(AQUI, 'restore_check')
RESTAURO_TOKENS = 24
RESTAURO_PERGUNTAS = ['What is 17 times 6? Answer with the number only.', 'Write one short sentence about the sea.',
                      'Translate to English: o gato dorme na janela.', 'Continue the list: Monday, Tuesday, Wednesday,']


def _restauro_carga():
    pid, _, inicio = pv.achar_processo(SES.get('pid'))
    return pid, inicio


def _restauro_mede():
    """Text and the chance of each chosen token, on the fixed questions."""
    r = []
    for p in RESTAURO_PERGUNTAS:
        txt, toks = measurements.pedir(p, RESTAURO_TOKENS)
        r.append({'texto': txt, 'chances': [[t, round(lp, 4)] for t, lp, _ in toks]})
    return r


def _restauro_quem(s):
    """Which file and engine the reference belongs to: another one does not count."""
    arq = next(iter(s.tensores.values()))['arq']
    try:
        st = os.stat(arq)
        marca = [st.st_size, int(st.st_mtime)]
    except OSError:
        marca = None
    return {'modelo': s.modelo, 'motor': s.motor, 'arquivo': marca}


def _restauro_arq(quem):
    return os.path.join(RESTAURO, f'{zlib.crc32(json.dumps([quem["modelo"], quem["motor"]]).encode()):08x}.json')


def _restauro_pesos(carga):
    """Every tensor edited in this load, in full, against the GGUF. Lets go of the lock between tensors so the panel does not freeze."""
    with TRAVA:
        s = sessao()
        nomes = sorted(set(s.est.get('tocados') or {}) | set(s.est['editados']))
        desde, total = s.est.get('tocados_desde'), len(s.ende)
    iguais, fora, sem, lidos = 0, [], [], 0
    for n in nomes:
        with TRAVA:
            s = sessao()
            if (s.pid, s.inicio) != carga:
                pv.fim('The model reloaded in the middle of the check. Start again.')
            try:
                d = pv.difere(s, n)
            except (OSError, SystemExit) as e:
                sem.append({'tensor': n, 'erro': str(getattr(e, 'msg', e))[:200]})
                continue
            lidos += s.tensores[n]['bytes']
        if d:
            fora.append({'tensor': n, 'bytes': d})
        else:
            iguais += 1
    v = 'falhou' if fora else 'sem evidencia' if sem or not nomes else 'ok'
    return {'veredito': v, 'conferidos': iguais + len(fora), 'iguais': iguais, 'diferentes': fora, 'nao_lidos': sem, 'mb': round(lidos / 2**20, 1),
            'desde': desde, 'editaveis': total}


def _restauro_estado(s):
    """Reads again the file the panel would use if it were reopened now, and compares it with what the panel holds in memory."""
    try:
        d = json.load(open(s.arq_estado))
    except (OSError, ValueError) as e:
        return {'veredito': 'falhou', 'motivo': 'ilegivel', 'erro': f'{type(e).__name__}: {e}'[:200]}
    if d.get('inicio') != s.inicio or d.get('modelo') != s.modelo:
        return {'veredito': 'falhou', 'motivo': 'outra carga'}
    campos = ('editados', 'conceitos', 'posse')
    sobras = {c: sorted(d[c]) for c in campos if d.get(c)}
    difere = [c for c in campos if (d.get(c) or {}) != (s.est.get(c) or {})]
    f = tabs._persistent_edits_carrega()                            # these come back by themselves when the model reloads
    fixas = sorted(k for k, v in f['itens'].items() if v) if f['ligada'] else []
    return {'veredito': 'falhou' if sobras or difere else 'ok', 'motivo': 'sobras' if sobras else 'memoria e disco' if difere else None,
            'sobras': sobras, 'difere': difere, 'fixas': fixas}


def _restauro_compara(ref, agora):
    """Only questions that repeated identically in the reference count as evidence."""
    casos = []
    for p, a, b, c in zip(ref['perguntas'], ref['r1'], ref['r2'], agora):
        if a != b:
            r = 'instavel'
        elif a['texto'] != c['texto']:
            r = 'texto'
        elif a['chances'] != c['chances']:
            r = 'chances'
        else:
            r = 'igual'
        casos.append({'pergunta': p, 'resultado': r, 'antes': a['texto'], 'agora': c['texto']})
    vale = [c['resultado'] for c in casos if c['resultado'] != 'instavel']
    v = 'sem evidencia' if not vale else 'falhou' if any(x != 'igual' for x in vale) else 'ok'
    return {'veredito': v, 'motivo': None if vale else 'instavel', 'casos': casos}


def _restauro_saida(s, carga):
    quem = _restauro_quem(s)
    try:
        ref = json.load(open(_restauro_arq(quem), encoding='utf-8'))
    except (OSError, ValueError):
        return {'veredito': 'sem evidencia', 'motivo': 'sem referencia'}
    if ref['quem'] != quem or ref['perguntas'] != RESTAURO_PERGUNTAS or ref['tokens'] != RESTAURO_TOKENS:
        return {'veredito': 'sem evidencia', 'motivo': 'referencia de outro arquivo', 'quando': ref['quando']}
    try:
        agora = _restauro_mede()
        if _restauro_carga() != carga:
            return {'veredito': 'sem evidencia', 'motivo': 'recarregou'}
    except (OSError, ValueError, KeyError, SystemExit) as e:
        return {'veredito': 'sem evidencia', 'motivo': 'motor', 'erro': f'{type(e).__name__}: {getattr(e, "msg", e)}'[:200]}
    return dict(_restauro_compara(ref, agora), quando=ref['quando'], mesma_carga=tuple(ref['carga']) == carga)


def a_restauro_referencia(_, q):
    """Measures the original model twice and keeps it: the output after a restore is compared with this."""
    with pv.reserva('Restore check', 'measuring the reference'):
        with TRAVA:
            s = sessao()
            carga = (s.pid, s.inicio)
            if s.est['editados']:
                pv.fim(f'{len(s.est["editados"])} tensor(s) edited. The reference only counts on the original model: use Restore all first.')
        p = _restauro_pesos(carga)
        if p['nao_lidos']:
            pv.fim(f'{len(p["nao_lidos"])} edited tensor(s) could not be checked ({p["nao_lidos"][0]["tensor"]}). The reference was not saved.')
        if p['diferentes']:
            pv.fim(f'{len(p["diferentes"])} tensor(s) do not match the disk ({p["diferentes"][0]["tensor"]}). The reference was not saved.')
        r1, r2 = _restauro_mede(), _restauro_mede()
        if _restauro_carga() != carga:
            pv.fim('The model reloaded in the middle of the measurement. The reference was not saved.')
        quem = _restauro_quem(s)
        d = {'quem': quem, 'carga': list(carga), 'quando': time.strftime('%d/%m/%Y %H:%M:%S'), 'perguntas': RESTAURO_PERGUNTAS, 'tokens': RESTAURO_TOKENS, 'r1': r1, 'r2': r2}
        os.makedirs(RESTAURO, exist_ok=True)
        arq = _restauro_arq(quem)
        with open(arq + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(arq + '.tmp', arq)
    return {'quando': d['quando'], 'perguntas': len(r1), 'estaveis': sum(a == b for a, b in zip(r1, r2))}


def a_restauro_verificar(_, q):
    """Writes no weight. The reservation keeps other tabs from editing during the check."""
    with pv.reserva('Restore check', 'checking weights, output and state'):
        with TRAVA:
            s = sessao()
            carga = (s.pid, s.inicio)
            estado = _restauro_estado(s)
        pesos = _restauro_pesos(carga)
        saida = _restauro_saida(s, carga)
    r = {'pesos': pesos, 'saida': saida, 'estado': estado, 'quando': time.strftime('%d/%m %H:%M:%S')}
    _diario(evento='restore check', **{k: r[k]['veredito'] for k in ('pesos', 'saida', 'estado')})
    return r


def a_direcoes(s, q):
    saida = []
    for c in sorted(glob.glob(AQUI + '/*.npy')):
        try:
            v = np.load(c, mmap_mode='r')
            if v.ndim == 1:
                saida.append({'arquivo': os.path.basename(c), 'tamanho': int(v.shape[0])})
        except Exception:
            pass
    return {'direcoes': saida}


def a_direcao(s, q):
    r = np.load(os.path.join(AQUI, os.path.basename(q['arquivo']))).astype(np.float32)
    r = r if r.ndim == 2 and len(r) > 1 else r.ravel()
    forca = float(q['forca'])
    familias = pv.alvos_de_direcao(s, r.shape[-1], q.get('alvos') or None)
    alvos = list(familias)
    t0 = time.time()
    pecas = [n for nomes in familias.values() for n in nomes]                                          # the same ones aplicar_direcao writes
    if not pecas:
        pv.fim(f'No tensor of this model takes a direction of {r.shape[-1]} numbers, among '
               f'{", ".join(alvos) or "the known families"}. Nothing was written.')
    for nome in pecas:
        pv.exigir(s, 'Editor', nome)
    n, sobra = pv.aplicar_direcao(s, r, forca, alvos, quieto=True)
    for nome in pecas:
        pv.tomar(s, 'Editor', nome)
    if forca == 0:  # strength 0 = original bytes: drop from the edited list
        for nome in list(s.est['editados']):
            if any(nome.endswith(a + '.weight') for a in alvos) and pv.difere(s, nome) == 0:
                s.est['editados'].pop(nome)
        pv.livro(s)
        s.salvar()
    return {'tensores': n, 'sobra': float(np.mean(sobra)) if sobra else None, 'seg': round(time.time() - t0, 2),
            'familias': {a: len(v) for a, v in familias.items()}}


def a_direcao_alvos(s, q):
    """Before applying: which families and which tensors the direction will write in this model."""
    r = np.load(os.path.join(AQUI, os.path.basename(q['arquivo'])), mmap_mode='r')
    largura = int(r.shape[-1])
    familias = pv.alvos_de_direcao(s, largura, q.get('alvos') or None)
    return {'largura': largura, 'tensores': sum(len(v) for v in familias.values()),
            'familias': [{'familia': a, 'tensores': len(v), 'nomes': v} for a, v in familias.items()]}


GDB_ROTA = """set pagination off
set confirm off
set auto-solib-add off
break gufo::models::FAMILIA::rocm::RouterTopK
commands
silent
printf "TOPK idx=%p w=%p exp=%u k=%u\\n", $rdx, $rcx, $r9d, *(unsigned int*)($rsp+8)
detach
quit
end
continue
"""


def _api():
    s = SES['s']
    return pv.url_motor(s.porta) if s is not None and s.motor != 'gufo' else pv.config_motor()['url'] or MODELO_API


def _modelo_id(api=None):
    """The model id of this model load. Cached only while the panel's engine is the same process."""
    s = SES['s']
    return pv.id_modelo(api or _api(), f'{s.pid}:{s.inicio}' if s is not None else None)


def _alvo():
    """(pid, start, engine, port) of the panel's engine, without opening its memory."""
    try:
        pid, _, inicio = pv.achar_processo(SES.get('pid'))
    except (OSError, SystemExit):
        if SES.get('pid') is None:
            raise
        pid, _, inicio = pv.achar_processo()
    return (pid, inicio) + tuple(pv.info_motor(pid))


def _pedir(texto, max_tokens, api=None, carga=None):
    api = api or _api()
    modelo = pv.id_modelo(api) if carga and carga.startswith('url:') else pv.id_modelo(api, carga) if carga else _modelo_id(api)
    corpo = {'model': modelo, 'messages': [{'role': 'user', 'content': texto}], 'temperature': 0, 'seed': 7,
             'max_tokens': max_tokens, 'reasoning_effort': 'none', 'cache_prompt': False}
    r = urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                      pv.cabecalhos()), timeout=300)
    return json.load(r)


def _familia(pid):
    """The model family name inside the engine changes between Gufo versions: read it from the binary itself."""
    with open(f'/proc/{pid}/exe', 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        i = m.find(b'4rocm10RouterTopKE')
        a = re.search(rb'_ZN4gufo6models(\d+)(\w+)$', m[max(0, i - 80):i]) if i >= 0 else None
    if not a or len(a.group(2)) != int(a.group(1)):
        pv.fim('Could not find the expert router in this engine/model.')
    return a.group(2).decode()


def achar_rota(s):
    """Once per model load: briefly stops the engine (gdb) in the function that picks the experts
    and reads from its arguments where the chosen indices and weights live. After that, reading is memory-only."""
    if s.est.get('rota'):
        return s.est['rota']
    arq = os.path.join(pv.ESTADO, 'rota.gdb')
    open(arq, 'w').write(GDB_ROTA.replace('FAMILIA', _familia(s.pid)))
    g = subprocess.Popen(['gdb', '-q', '-batch', '-p', str(s.pid), '-x', arq], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    achado, pronto = {}, threading.Event()

    def le():
        for l in g.stdout:
            if l.startswith('Breakpoint 1'):
                pronto.set()
            m = re.match(r'TOPK idx=(0x[0-9a-f]+) w=(0x[0-9a-f]+) exp=(\d+) k=(\d+)', l)
            if m:
                achado.update(idx=int(m.group(1), 16), w=int(m.group(2), 16), exp=int(m.group(3)), k=int(m.group(4)))
    t = threading.Thread(target=le, daemon=True)
    t.start()
    try:
        if not pronto.wait(60):
            pv.fim('gdb could not attach to the engine.')
        time.sleep(1.5)
        _pedir('hi', 1)
        g.wait(30)
    finally:
        if g.poll() is None:
            g.terminate()      # SIGTERM: gdb releases the process and removes the breakpoint
            g.wait(20)
    t.join(5)
    if not achado or not 0 < achado['k'] <= 64 or achado['exp'] <= 0:
        pv.fim('Could not find the expert router in this engine/model.')
    s.est['rota'] = achado
    s.salvar()
    return achado


def capturar(pid, rota, pedir):
    """Reads the chosen-experts block in a loop while the model processes the request.
    The block is shared by all layers, so each stable change is one layer, in order."""
    fd = os.open(f'/proc/{pid}/mem', os.O_RDONLY)
    idx, w = rota['idx'], rota['w']
    cap = w - idx if 0 < w - idx <= (8 << 20) else (64 << 10)
    res, fotos = {}, []

    def roda():
        try:
            res['r'] = pedir()
        except Exception as e:
            res['e'] = e
    th = threading.Thread(target=roda)
    try:
        ant = os.pread(fd, 4096, idx)
        ultimo = ant
        th.start()
        while th.is_alive():
            b = os.pread(fd, 4096, idx)
            if b == ant and b != ultimo:
                fotos.append((os.pread(fd, cap, idx), os.pread(fd, cap, w)))
                ultimo = b
            ant = b
    finally:
        os.close(fd)
    if 'e' in res:
        raise res['e']
    return res['r'], fotos, cap


def a_perguntar(_, q):
    try:
        pid, inicio, motor, porta = _alvo()
    except (OSError, SystemExit):
        api = pv.config_motor()['url']
        if not api:
            raise
        t0 = time.time()                                 # URL-only engine (another machine, container): there is no local process to find
        d = _pedir(q['texto'], int(q.get('max_tokens', 160)), api, 'url:' + api)
        return {'resposta': d['choices'][0]['message'].get('content') or '', 'seg': round(time.time() - t0, 1), 'ativ': None,
                'aviso': 'engine reached only by URL: without a local process, there is no activation map and no editing'}
    if motor != 'gufo':                                  # the chat only needs the engine port: it does not open its memory
        t0 = time.time()
        d = _pedir(q['texto'], int(q.get('max_tokens', 160)), pv.url_motor(porta), f'{pid}:{inicio}')
        return {'resposta': d['choices'][0]['message'].get('content') or '', 'seg': round(time.time() - t0, 1), 'ativ': None,
                'aviso': 'the activation map only exists on gufo (expert model)'}
    with TRAVA:
        s = sessao()
        rota = achar_rota(s) if s.motor == 'gufo' else None
        pid = s.pid
        camadas = 1 + max(int(n.split('.')[1]) for n in s.tensores if n.startswith('blk.'))
    t0 = time.time()
    if rota is None:
        d = _pedir(q['texto'], int(q.get('max_tokens', 160)))
        return {'resposta': d['choices'][0]['message'].get('content') or '', 'seg': round(time.time() - t0, 1), 'ativ': None,
                'aviso': 'the activation map only exists on gufo (expert model)'}
    d, fotos, cap = capturar(pid, rota, lambda: _pedir(q['texto'], int(q.get('max_tokens', 160))))
    saida = {'resposta': d['choices'][0]['message'].get('content') or '', 'seg': round(time.time() - t0, 1)}
    n, k, ne = d['usage']['prompt_tokens'], rota['k'], rota['exp']
    if len(fotos) < camadas or n * k * 4 > cap:
        saida['ativ'] = None
        saida['aviso'] = f'activation not read ({len(fotos)} snapshots for {camadas} layers, {n} tokens)'
        return saida
    mapa, invalidas = [], 0
    for bi, bw in fotos[:camadas]:
        g = np.frombuffer(bi, '<i4', n * k).reshape(n, k)
        w = np.frombuffer(bw, '<f4', n * k).reshape(n, k)
        ok = ((g >= 0) & (g < ne)).all(1)
        invalidas += int((~ok).sum())
        soma = np.zeros(ne, np.float64)
        np.add.at(soma, g[ok].ravel(), w[ok].ravel())
        mapa.append([round(float(v), 3) for v in soma])
    saida['ativ'] = {'tokens': n, 'k': k, 'especialistas': ne, 'camadas': camadas, 'mapa': mapa, 'invalidas': invalidas,
                     'fotos': len(fotos)}
    return saida


# ---------- concepts: topic -> experts -> contribution -> before/after ----------
CONCEITOS = os.path.join(AQUI, 'conceitos')


def _arq_conceito(nome):
    limpo = re.sub(r'[^\w\-]+', '_', (nome or '').strip())[:50]
    if not limpo:
        pv.fim('give the concept a name')
    return os.path.join(CONCEITOS, limpo + '.json')


def _linhas(v):
    if isinstance(v, str):
        v = v.split('\n')
    return [x.strip() for x in (v or []) if x.strip()]


def _uso(texto):
    r = a_perguntar(None, {'texto': texto, 'max_tokens': 1})
    if not r.get('ativ'):
        pv.fim(r.get('aviso') or 'activation not read')
    return np.array(r['ativ']['mapa']) / r['ativ']['tokens']


def _ler_conceito(nome):
    arq = _arq_conceito(nome)
    if not os.path.exists(arq):
        pv.fim('concept not found')
    return json.load(open(arq, encoding='utf-8'))


def _gravar_conceito(c):
    os.makedirs(CONCEITOS, exist_ok=True)
    arq = _arq_conceito(c['nome'])
    json.dump(c, open(arq + '.tmp', 'w', encoding='utf-8'))
    os.replace(arq + '.tmp', arq)


def a_conceito_achar(_, q):
    """Runs the topic sentences and the contrast sentences and picks the experts used only on the topic."""
    A, B = _linhas(q.get('frases')), _linhas(q.get('contraste'))
    if len(A) < 4 or len(B) < 4:
        pv.fim('Give at least 4 topic sentences and 4 contrast sentences (one per line).')
    N, minA, maxB = int(q.get('por_camada', 6)), float(q.get('apoio', 0.75)), float(q.get('vaza', 0.25))
    t0 = time.time()
    ua, ub = np.array([_uso(x) for x in A]), np.array([_uso(x) for x in B])
    ma, mb = ua.mean(0), ub.mean(0)
    apA, apB = (ua > 0).mean(0), (ub > 0).mean(0)
    nota = np.where((apA >= minA) & (apB <= maxB), ma - mb, -1.0)
    alvo = [(L, int(e)) for L in range(nota.shape[0]) for e in np.argsort(-nota[L])[:N] if nota[L][e] > 0]
    if not alvo:
        pv.fim('No expert was specific to the topic. Use sentences more alike each other or a more different contrast.')
    so, base = set(alvo), (ma + mb) / 2
    acaso = []
    for semente in range(3):                       # controls: same layer and similar usage frequency
        rnd, usados, grupo = random.Random(semente), set(), []
        for L, e in alvo:
            cand = [int(x) for x in np.flatnonzero(base[L] > 0) if (L, int(x)) not in so and (L, int(x)) not in usados]
            if not cand:
                continue
            cand.sort(key=lambda x: abs(base[L][x] - base[L][e]))
            x = rnd.choice(cand[:6])
            usados.add((L, x))
            grupo.append([L, x])
        acaso.append(grupo)
    velho = {}
    try:
        velho = _ler_conceito(q['nome'])
    except SystemExit:
        pass
    c = {'nome': re.sub(r'[^\w\-]+', '_', q['nome'].strip())[:50], 'criado': time.strftime('%d/%m/%Y %H:%M'), 'frases': A, 'contraste': B,
         'por_camada': N, 'alvo': [[L, e, round(float(ma[L][e]), 4), round(float(mb[L][e]), 4), round(float(apA[L][e]), 2), round(float(apB[L][e]), 2)] for L, e in alvo],
         'uso_a': [[round(float(ua[i][L][e]), 4) for i in range(len(A))] for L, e in alvo],
         'uso_b': [[round(float(ub[i][L][e]), 4) for i in range(len(B))] for L, e in alvo],
         'acaso': acaso, 'p_assunto': velho.get('p_assunto', []), 'p_controle': velho.get('p_controle', []), 'bancada': None}
    _gravar_conceito(c)
    c['seg'] = round(time.time() - t0, 1)
    return c


def a_conceitos(s, q):
    saida = []
    for arq in sorted(glob.glob(CONCEITOS + '/*.json'), key=os.path.getmtime, reverse=True):
        try:
            c = json.load(open(arq, encoding='utf-8'))
            saida.append({'nome': c['nome'], 'n': len(c['alvo']), 'criado': c['criado']})
        except Exception:
            pass
    return {'conceitos': saida, 'forcas': s.est.get('conceitos', {})}


def a_conceito(s, q):
    c = _ler_conceito(q['nome'])
    c['forca'] = s.est.get('conceitos', {}).get(c['nome'], 1)
    return c


def a_conceito_apagar(s, q):
    arq = _arq_conceito(q['nome'])
    if os.path.exists(arq):
        os.remove(arq)
    return {'ok': True}


def _exige_blocos(s, lista):
    """{tensor: rows of the requested experts}, already checked against the other owners."""
    pecas = {}
    for L, e in lista:
        nome = f'blk.{L}.ffn_down_exps.weight'
        pecas.setdefault(nome, []).extend(_trecho(s.tensor(nome)[0], None, e))
    for nome in pecas:
        pecas[nome] = pv._junta(pecas[nome], [])
        pv.exigir(s, 'Editor', nome, pecas[nome])
    return pecas


def _contribuicao(s, lista, f, nota):
    """Sets each expert's output (ffn_down_exps) to f times the value ON DISK. Does not accumulate."""
    pecas = _exige_blocos(s, lista)
    falta = dict(pecas)
    for L, e in lista:
        nome = f'blk.{L}.ffn_down_exps.weight'
        t, end = s.tensor(nome)
        if nome in falta:
            pv.tomar(s, 'Editor', nome, falta.pop(nome))
        ne, nb = pv.LEITURA[t['tipo']]
        tam = t['dims'][0] * t['dims'][1] // ne * nb
        bruto = pv.amostra_disco(t, e * tam, tam)
        if f != 1:
            x = pv.para_numeros(t['tipo'], bruto)
            bruto = pv.para_bytes(t['tipo'], (x * np.float32(f)).astype(np.float32), x, bruto)
        s.mem.gravar(end + e * tam, bruto)
        limpos = s.est.setdefault('conc_limpo', {})
        if nome not in s.est['editados']:
            limpos[nome] = {}
        if nome in limpos:
            limpos[nome][str(e)] = f
            if all(v == 1 for v in limpos[nome].values()):      # every touched block is back to the disk value
                s.est['editados'].pop(nome, None)
                limpos.pop(nome)
                continue
        notas = s.est['editados'].setdefault(nome, [])
        if not notas or not notas[-1].endswith(nota):
            notas.append(time.strftime('%d/%m %H:%M:%S ') + nota)
    for nome in pecas if f == 1 else ():
        pv.aparar(s, 'Editor', nome)
    pv.livro(s)
    s.salvar()


def _grupo(c, grupo):
    return [x[:2] for x in c['alvo']] if grupo == 'conceito' else c['acaso'][int(grupo[-1])]


def _forca(nome, grupo, f, hist=True, pela_tela=False):
    c = _ler_conceito(nome)
    with TRAVA:
        if pela_tela:                                # trial and bench get here already holding the reservation
            pv.exigir_livre()
        s = sessao()
        if hist:
            with Operacao(s, 'conceito', {'nome': c['nome'], 'grupo': grupo, 'forca': f}):
                _contribuicao(s, _grupo(c, grupo), f, f'concept {c["nome"]} ({grupo}) at {f}')
        else:
            _contribuicao(s, _grupo(c, grupo), f, f'concept {c["nome"]} ({grupo}) at {f}')
        if grupo == 'conceito':
            ativos = s.est.setdefault('conceitos', {})
            if f == 1:
                ativos.pop(c['nome'], None)
            else:
                ativos[c['nome']] = f
            s.salvar()
    return c


def a_conceito_forca(_, q):
    f = float(q['forca'])
    if not 0 <= f <= 4:
        pv.fim('contribution must be between 0 and 4')
    c = _forca(q['nome'], q.get('grupo', 'conceito'), f, pela_tela=True)
    return {'especialistas': len(c['alvo']), 'forca': f}


DIARIO = os.path.join(AQUI, 'diario.jsonl')
ENSAIO = {'timer': None, 'info': None, 'ficha': None}         # ficha = the panel's single reservation, from arming to restoring
ENSAIO_ARQ = os.path.join(AQUI, 'ensaio_em_curso.json')      # if the server dies with a trial on, the restart restores


def _diario(**campos):
    """One line per event, written BEFORE any trial edit: survives a trial that breaks the model."""
    campos = dict(quando=time.strftime('%d/%m/%Y %H:%M:%S'), **campos)
    with open(DIARIO, 'a', encoding='utf-8') as f:
        f.write(json.dumps(campos, ensure_ascii=False) + '\n')
    return campos


def a_diario(s, q):
    n = int(q.get('n', 15))
    try:
        linhas = open(DIARIO, encoding='utf-8').read().splitlines()[-n:]
    except OSError:
        linhas = []
    return {'linhas': [json.loads(x) for x in linhas], 'ensaio': ENSAIO['info']}


def _fim_ensaio(ficha=None):
    """Once per trial, and it only touches what belongs to that trial: the timer and an error while arming can arrive together."""
    ficha = ficha or ENSAIO['ficha']
    eu = object()
    if ficha is None or ficha.setdefault('fim', eu) is not eu:
        return
    info = ENSAIO['info'] or {}
    try:
        _forca(info['nome'], 'conceito', 1)
        with TRAVA:
            resto = len(sessao().est['editados'])
        _diario(evento='trial restored', nome=info.get('nome'), tensores_ainda_diferentes=resto)
    except BaseException as e:
        _diario(evento='trial: FAILED to restore', nome=info.get('nome'), erro=str(getattr(e, 'msg', e)))
    finally:
        ENSAIO['timer'], ENSAIO['info'] = None, None
        try:
            if os.path.exists(ENSAIO_ARQ):
                os.remove(ENSAIO_ARQ)
        finally:
            pv.soltar(ficha)


def a_conceito_ensaio(_, q):
    """Turns a concept on for a limited time. The server arms the restore BEFORE writing and restores on its own when time is up."""
    c = _ler_conceito(q['nome'])
    f, seg = float(q['forca']), int(q.get('segundos', 120))
    if not 0 <= f <= 2 or not 10 <= seg <= 600:
        pv.fim('contribution between 0 and 2, time limit between 10 and 600 seconds')
    # with the concept on, the owner keeps editing and Conhecer keeps measuring; the other tabs wait
    ficha = pv.pegar('Editor', f'trial of concept {c["nome"]}', passa=('Editor', 'Conhecer'))
    ENSAIO['ficha'], timer, armado = ficha, None, False
    try:
        with TRAVA:
            if sessao().est['editados']:
                pv.fim('The model differs from disk. Restore everything before a trial.')
        info = _diario(evento='trial armed', nome=c['nome'], forca=f, segundos=seg, previsao=q.get('previsao', ''),
                                 desisto_se=q.get('desisto_se', ''), especialistas=len(c['alvo']),
                                 edicao=measurements.guardar_edicao('ensaio', {'conceito': c['nome'], 'forca': f, 'segundos': seg, 'previsao': q.get('previsao', ''),
                                                                          'desisto_se': q.get('desisto_se', ''), 'alvo': [x[:2] for x in c['alvo']],
                                                                          'expandida': [{'tensor': f'blk.{x[0]}.ffn_down_exps.weight', 'bloco': x[1], 'op': 'mul', 'valor': f} for x in c['alvo']]}))
        ENSAIO['info'], armado = info, True
        json.dump(info, open(ENSAIO_ARQ, 'w'))
        timer = ENSAIO['timer'] = threading.Timer(seg, _fim_ensaio, (ficha,))
        timer.daemon = True
        timer.start()
        _forca(c['nome'], 'conceito', f)
    except BaseException:
        if timer:
            timer.cancel()
        if armado:
            _fim_ensaio(ficha)
        else:
            pv.soltar(ficha)
        raise
    return {'ligado': c['nome'], 'forca': f, 'restaura_sozinho_em_segundos': seg}


def _plano(x):
    import unicodedata
    return ''.join(c for c in unicodedata.normalize('NFD', x.lower()) if unicodedata.category(c) != 'Mn')


def _gabarito(v):
    saida = []
    for x in _linhas(v):
        a, _, b = x.partition('=>')
        saida.append((a.strip(), [_plano(g.strip()) for g in b.split('|') if g.strip()]))
    return saida


def a_conceito_bancada(_, q):
    """Same questions under 4 conditions: original, concept at the requested contribution, and 2 random groups."""
    c = _ler_conceito(q['nome'])
    ga, gb = _gabarito(q.get('p_assunto')), _gabarito(q.get('p_controle'))
    pa, pb = [x[0] for x in ga], [x[0] for x in gb]
    esperado = [x[1] for x in ga + gb]
    if not pa or not pb:
        pv.fim('Give at least 1 topic question and 1 off-topic question (not among the sentences used to find the experts).')
    with pv.reserva('Editor', f'bench of concept {c["nome"]}'):
        return _bancada(q, c, pa, pb, esperado)


def _bancada(q, c, pa, pb, esperado):
    with TRAVA:
        for g in ('conceito', 'acaso0', 'acaso1'):
            _exige_blocos(sessao(), _grupo(c, g))
    f, mt = float(q.get('forca', 0)), int(q.get('max_tokens', 90))
    ident_e = measurements.guardar_edicao('bancada', {'conceito': c['nome'], 'forca': f, 'objetivo': q.get('objetivo', ''), 'previsao': q.get('previsao', ''),
                                                  'desisto_se': q.get('desisto_se', ''), 'alvo': [x[:2] for x in c['alvo']], 'acaso': c['acaso'][:2],
                                                  'expandida': [{'tensor': f'blk.{x[0]}.ffn_down_exps.weight', 'bloco': x[1], 'op': 'mul', 'valor': f} for x in c['alvo']]})
    with TRAVA:
        antes = sessao().est.get('conceitos', {}).get(c['nome'], 1)
    t0 = time.time()
    perguntas = [(x, 'assunto') for x in pa] + [(x, 'controle') for x in pb]
    conds, resp = [('original', None), ('conceito', 'conceito'), ('acaso 1', 'acaso0'), ('acaso 2', 'acaso1')], {}
    try:
        _forca(c['nome'], 'conceito', 1, False)
        for nome_c, grupo in conds:
            if grupo:
                _forca(c['nome'], grupo, f, False)
            resp[nome_c] = [_pedir(x, mt)['choices'][0]['message'].get('content') or '' for x, _ in perguntas]
            if grupo:
                _forca(c['nome'], grupo, 1, False)
    finally:
        for g in ('conceito', 'acaso0', 'acaso1'):
            _forca(c['nome'], g, 1, False)
        if antes != 1:
            _forca(c['nome'], 'conceito', antes, False)
    linhas, media = [], {}
    for i, (x, tipo) in enumerate(perguntas):
        linhas.append({'pergunta': x, 'tipo': tipo, 'respostas': {n: resp[n][i] for n, _ in conds}, 'esperado': esperado[i],
                       'acerto': {n: any(g in _plano(resp[n][i]) for g in esperado[i]) for n, _ in conds} if esperado[i] else None,
                       'igual': {n: round(difflib.SequenceMatcher(None, resp['original'][i], resp[n][i]).ratio(), 2) for n, _ in conds[1:]}})
    for n, _ in conds[1:]:
        media[n] = {tp: round(float(np.mean([l['igual'][n] for l in linhas if l['tipo'] == tp])), 2) for tp in ('assunto', 'controle')}
    acerto = None
    if any(esperado):
        acerto = {n: {tp: '%d of %d' % (sum(1 for l in linhas if l['tipo'] == tp and l['acerto'] and l['acerto'][n]), sum(1 for l in linhas if l['tipo'] == tp and l['acerto'] is not None))
                      for tp in ('assunto', 'controle')} for n, _ in conds}
    _diario(evento='bench', nome=c['nome'], forca=f, edicao=ident_e, igual_ao_original=media, acerto_no_gabarito=acerto, objetivo=q.get('objetivo', ''),
            previsao=q.get('previsao', ''), desisto_se=q.get('desisto_se', ''))
    c.update({'p_assunto': _linhas(q.get('p_assunto')), 'p_controle': _linhas(q.get('p_controle')), 'bancada': {'forca': f, 'edicao': ident_e, 'acerto': acerto, 'quando': time.strftime('%d/%m %H:%M'), 'linhas': linhas, 'media': media,
                                                           'seg': round(time.time() - t0, 1)}})
    _gravar_conceito(c)
    return c['bancada']


def a_linha_vetor(s, q):
    """Add (modo somar) or write (modo fixar) a whole vector on rows of a tensor.
    itens: [{linha, vetor, modo, bloco}]. With 'nota', the change goes to the log as one short line."""
    nome = q['t']
    itens = q.get('itens') or [{'linha': q['linha'], 'vetor': q['vetor'], 'modo': q.get('modo', 'somar')}]
    tot, t = 0, s.tensor(nome)[0]
    pv.tomar(s, 'Editor', nome, pv._junta([], [x for it in itens for x in _trecho(t, int(it['linha']), int(it.get('bloco', 0)))]))
    for it in itens:
        v = np.asarray(it['vetor'], np.float32)
        fixar = it.get('modo', 'somar') == 'fixar'

        def f(x, v=v, fixar=fixar):
            if x.shape != v.shape:
                pv.fim(f'the vector has {v.shape[0]} values and the row has {x.shape[0]}')
            return v.copy() if fixar else x + v
        tot += pv.percorrer(s, nome, int(it['linha']), int(it.get('bloco', 0)), f)[2]
    if tot:
        s.marcar(nome, q.get('nota') or f'vector on {len(itens)} row(s)')
    else:
        pv.aparar(s, 'Editor', nome)
    if q.get('nota'):
        _diario(evento='manual: linha_vetor', tensor=nome, linhas=[int(it['linha']) for it in itens], nota=q['nota'], mudados=tot)
    return {'mudados': tot}


def a_reserva(_, q):
    """For an outside script that edits over HTTP in several requests: it holds the reservation from start to end, and its writes
    go through. Valid while process pid exists: if the script dies, the reservation is released on its own."""
    pid = int(q['pid'])
    if q.get('soltar'):
        pv.soltar_pid(pid)
    else:
        pv.pegar(q.get('quem') or 'script', q.get('oque') or '', passa=('Editor',), pid=pid)
    return {'ok': True}


ROTAS = {'reserva': a_reserva, 'linha_vetor': a_linha_vetor, 'estado': a_estado, 'tensores': a_tensores, 'ler': a_ler, 'por': a_por, 'op': a_op, 'buscar': a_buscar,
         'restaurar': a_restaurar, 'direcoes': a_direcoes, 'direcao': a_direcao, 'direcao_alvos': a_direcao_alvos, 'capacidades': a_capacidades, 'conferir_escrita': a_conferir_escrita, 'perguntar': a_perguntar,
         'desfazer': a_desfazer, 'imagem': a_imagem, 'copiar': a_copiar, 'edicoes': a_edicoes, 'salvar': a_salvar,
         'carregar': a_carregar, 'apagar_edicao': a_apagar_edicao, 'conceitos': a_conceitos, 'conceito': a_conceito,
         'conceito_achar': a_conceito_achar, 'conceito_apagar': a_conceito_apagar, 'conceito_forca': a_conceito_forca,
         'conceito_bancada': a_conceito_bancada, 'processos': a_processos, 'processo': a_processo,
         'tornar_editavel': a_tornar_editavel, 'estat': a_estat, 'diario': a_diario,
         'conceito_ensaio': a_conceito_ensaio, 'restauro_referencia': a_restauro_referencia, 'restauro_verificar': a_restauro_verificar,
         'exportar': a_exportar, 'exportar_estado': a_exportar_estado}
COM_HIST = {'linha_vetor', 'por', 'op', 'direcao', 'restaurar', 'copiar', 'carregar'}
# Routes that leave an edit on or touch what the owner did: UI (browser) only. A guard against mistakes, not against attacks.
SO_DONO = {'linha_vetor', 'por', 'op', 'direcao', 'conceito_forca', 'carregar', 'copiar', 'salvar', 'apagar_edicao', 'conceito_apagar', 'tornar_editavel',
           'processo', 'desfazer', 'restaurar', 'reserva', 'restauro_referencia', 'restauro_verificar', 'exportar'}
ESCREVE = COM_HIST | {'desfazer', 'tornar_editavel'}      # do not get in the middle of a job (conceito_forca checks in _forca)
MANUAL = (COM_HIST - {'linha_vetor'}) | {'conceito_forca', 'salvar', 'apagar_edicao', 'desfazer', 'conceito_apagar', 'tornar_editavel'}   # what the owner does by hand goes to the log
ULTIMA_BUSCA = {}
SEM_TRAVA = {'perguntar', 'conceito_achar', 'conceito_forca', 'conceito_bancada', 'conceito_ensaio', 'reserva', 'restauro_referencia', 'restauro_verificar', 'exportar', 'exportar_estado'}


import measurements
import sandbox
import tabs
import model_tabs
ROTAS.update(measurements.grader_rotas())
ROTAS.update(measurements.agent_sandbox_rotas())
ROTAS.update(measurements.conhecer_rotas())
ROTAS.update(sandbox.rotas())
ROTAS.update(measurements.caminho_rotas())
ROTAS.update(tabs.answer_edit_rotas())
ROTAS.update(tabs.state_map_rotas())
ROTAS.update(tabs.tensor_names_rotas())
ROTAS.update(tabs.steering_rotas())
ROTAS.update(tabs.validation_rotas())
ROTAS.update(tabs.presets_rotas())
ROTAS.update(tabs.outlier_scan_rotas())
ROTAS.update(tabs.expert_pruning_rotas())
ROTAS.update(tabs.persistent_edits_rotas())
ROTAS.update(tabs.partial_load_rotas())
ROTAS.update(tabs.pulse_rotas())
ROTAS.update(tabs.preparar_rotas())
ROTAS.update(tabs.debugger_rotas())
ROTAS.update(tabs.trace_rotas())
ROTAS.update(tabs.model_inspection_rotas())
ROTAS.update(model_tabs.weight_shapes_rotas())
ROTAS.update(model_tabs.moe_scanner_aba_rotas())
ROTAS.update(model_tabs.visuals_rotas())
ROTAS.update(model_tabs.method_tools_rotas())
ROTAS.update(model_tabs.edit_tools_rotas())
ROTAS.update(model_tabs.fix_answer_rotas())
ROTAS.update(model_tabs.damage_map_rotas())
ROTAS.update(model_tabs.diff_repair_rotas())
ROTAS.update(model_tabs.finetune_diff_rotas())
ROTAS.update(model_tabs.part_cards_rotas())
ROTAS.update(model_tabs.attention_heads_rotas())
ROTAS.update(model_tabs.creativity_rotas())
ROTAS.update(model_tabs.family_effect_rotas())
ROTAS.update(model_tabs.subject_map_rotas())
ROTAS.update(model_tabs.circuit_maker_rotas())
ROTAS.update(model_tabs.layer_translator_rotas())
ROTAS.update(model_tabs.ple_reader_rotas())
ROTAS.update(model_tabs.token_experts_rotas())
ROTAS.update(model_tabs.layer_twins_rotas())
ROTAS.update(model_tabs.retention_map_rotas())
ROTAS.update(model_tabs.model_manual_rotas())
ROTAS.update(model_tabs.architecture_3d_rotas())
SEM_TRAVA |= set(measurements.agent_sandbox_rotas()) | set(measurements.conhecer_rotas()) | set(sandbox.rotas()) | set(measurements.caminho_rotas()) | set(measurements.grader_rotas()) | set(model_tabs.moe_scanner_aba_rotas()) | set(model_tabs.visuals_rotas())


def executa(nome, q):
    if nome in SEM_TRAVA:
        return ROTAS[nome](None, q)
    with TRAVA:
        if nome in ESCREVE:
            pv.exigir_livre()
        ses = sessao()
        if nome in COM_HIST:
            o = Operacao(ses, nome, q)
            with o:
                r = ROTAS[nome](ses, q)
            return _com_conferencia(ses, nome, o, r)
        return ROTAS[nome](ses, q)


_PAGINAS = {'marca': None, 'partes': {}}


def _pagina(nome):
    """The part of panel.html that used to be the file `nome`, byte for byte. Read again when the file changes: page edits need no restart."""
    arq = os.path.join(AQUI, 'panel.html')
    st = os.stat(arq)
    marca = (st.st_mtime_ns, st.st_size, st.st_ino)
    if _PAGINAS['marca'] != marca:
        p = re.split(rb'(?m)^<!-- ===== \w+ (\w+) \(\w+ \w+\.html\) ===== -->\n', open(arq, 'rb').read())
        _PAGINAS.update(partes={n.decode() + '.html': t[:-1] for n, t in zip(p[1::2], p[2::2])}, marca=marca)
    return _PAGINAS['partes'][nome]


NOVAS = {'moe_scanner', 'weight_shapes', 'model_inspection', 'answer_grid', 'expert_board', 'word_circuit', 'layer_tracks', 'edit_timeline',
         'tensor_map', 'word_set', 'coord_tokens', 'effect_test', 'edit_pair', 'edit_bisect', 'fix_answer', 'damage_map',
         'diff_repair', 'finetune_diff', 'part_cards', 'attention_heads', 'creativity', 'model_manual', 'retention_map', 'layer_twins', 'token_experts',
         'ple_reader', 'layer_translator', 'circuit_maker', 'edit_dose', 'layer_restore', 'subjects', 'architecture_3d'}      # tabs served from panel.html by their own name


class Pedido(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _envia(self, codigo, corpo, tipo='application/json'):
        dados = corpo if isinstance(corpo, bytes) else json.dumps(corpo).encode()
        if tipo == 'text/html' and urlparse(self.path).path not in ('/', '/index.html'):      # every tab gets the shared focus
            i = dados.rfind(b'</body>')
            dados = dados[:i] + b'<script src="/bindings.js"></script>' + dados[i:] if i >= 0 else dados
        self.send_response(codigo)
        self.send_header('Content-Type', tipo + '; charset=utf-8')
        self.send_header('Content-Length', str(len(dados)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(dados)

    def _trata(self, corpo):
        if not any(ipaddress.ip_address(self.client_address[0]) in r for r in REDES):
            return self._envia(403, {'erro': 'local network only'})
        u = urlparse(self.path)
        if u.path in ('/', '/index.html'):
            return self._envia(200, _pagina('panel.html'), 'text/html')
        if u.path == '/panel.css':
            return self._envia(200, open(os.path.join(AQUI, 'panel.css'), 'rb').read(), 'text/css')
        if u.path == '/bindings.js':
            return self._envia(200, open(os.path.join(AQUI, 'bindings.js'), 'rb').read(), 'text/javascript')
        if u.path[1:] in NOVAS:
            return self._envia(200, _pagina(u.path[1:] + '.html'), 'text/html')
        if u.path in ('/weight_editor', '/state_map', '/tensor_names', '/steering'):
            return self._envia(200, _pagina({'/weight_editor': 'weight_editor.html', '/state_map': 'state_map.html', '/tensor_names': 'tensor_names.html', '/steering': 'steering.html'}[u.path]), 'text/html')
        if u.path == '/persistent_edits':
            return self._envia(200, _pagina('persistent_edits.html'), 'text/html')
        if u.path == '/partial_load':
            return self._envia(200, _pagina('partial_load.html'), 'text/html')
        if u.path == '/expert_pruning':
            return self._envia(200, _pagina('expert_pruning.html'), 'text/html')
        if u.path == '/outlier_scan':
            return self._envia(200, _pagina('outlier_scan.html'), 'text/html')
        if u.path == '/presets':
            return self._envia(200, _pagina('presets.html'), 'text/html')
        if u.path == '/validation':
            return self._envia(200, _pagina('validation.html'), 'text/html')
        if u.path == '/answer_edit':
            return self._envia(200, _pagina('answer_edit.html'), 'text/html')
        if u.path == '/pulse':
            return self._envia(200, _pagina('pulse.html'), 'text/html')
        if u.path == '/debugger':
            return self._envia(200, _pagina('debugger.html'), 'text/html')
        if u.path == '/trace':
            return self._envia(200, _pagina('trace.html'), 'text/html')
        if u.path == '/trace_compare':
            return self._envia(200, _pagina('trace_compare.html'), 'text/html')
        if u.path == '/agent_sandbox':
            return self._envia(200, _pagina('agent_sandbox.html'), 'text/html')
        nome = u.path.replace('/api/', '', 1)
        if not u.path.startswith('/api/') or nome not in ROTAS:
            return self._envia(404, {'erro': 'not found'})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        q.update(corpo or {})
        recusa = sandbox.autoriza(nome, q, self.client_address[0], self.headers)
        if recusa:
            return self._envia(403, {'erro': recusa})
        try:
            saida = executa(nome, q)
            if nome == 'buscar':
                ULTIMA_BUSCA.clear()
                ULTIMA_BUSCA.update(q)
            if nome in MANUAL:
                _diario(evento='manual: ' + nome, pedido=q, resultado=str(saida)[:300],
                        **({'busca_usada': dict(ULTIMA_BUSCA)} if q.get('alcance') == 'achados' else {}))
            self._envia(200, saida)
        except SystemExit as e:
            self._envia(400, {'erro': getattr(e, 'msg', 'erro')})
        except Exception as e:
            self._envia(500, {'erro': f'{type(e).__name__}: {e}'})

    def do_GET(self):
        self._trata(None)

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        self._trata(json.loads(self.rfile.read(n) or b'{}'))


if __name__ == '__main__':
    measurements.agent_sandbox_ligar(sys.modules[__name__])
    measurements.conhecer_ligar(sys.modules[__name__])
    measurements.caminho_ligar(sys.modules[__name__])
    measurements.medida_ligar(sys.modules[__name__])
    measurements.grader_ligar(sys.modules[__name__])
    sandbox.ligar(sys.modules[__name__])
    tabs.answer_edit_ligar(sys.modules[__name__])
    tabs.state_map_ligar(sys.modules[__name__])
    tabs.tensor_names_ligar(sys.modules[__name__])
    tabs.steering_ligar(sys.modules[__name__])
    tabs.validation_ligar(sys.modules[__name__])
    tabs.presets_ligar(sys.modules[__name__])
    tabs.outlier_scan_ligar(sys.modules[__name__])
    tabs.expert_pruning_ligar(sys.modules[__name__])
    tabs.persistent_edits_ligar(sys.modules[__name__])
    tabs.partial_load_ligar(sys.modules[__name__])
    tabs.pulse_ligar(sys.modules[__name__])
    tabs.preparar_ligar(sys.modules[__name__])
    tabs.debugger_ligar(sys.modules[__name__])
    tabs.trace_ligar(sys.modules[__name__])
    tabs.model_inspection_ligar(sys.modules[__name__])
    model_tabs.weight_shapes_ligar(sys.modules[__name__])
    model_tabs.method_tools_ligar(sys.modules[__name__])
    model_tabs.edit_tools_ligar(sys.modules[__name__])
    model_tabs.fix_answer_ligar(sys.modules[__name__])
    model_tabs.damage_map_ligar(sys.modules[__name__])
    model_tabs.diff_repair_ligar(sys.modules[__name__])
    model_tabs.finetune_diff_ligar(sys.modules[__name__])
    model_tabs.part_cards_ligar(sys.modules[__name__])
    model_tabs.attention_heads_ligar(sys.modules[__name__])
    model_tabs.creativity_ligar(sys.modules[__name__])
    model_tabs.family_effect_ligar(sys.modules[__name__])
    model_tabs.subject_map_ligar(sys.modules[__name__])
    model_tabs.circuit_maker_ligar(sys.modules[__name__])
    model_tabs.layer_translator_ligar(sys.modules[__name__])
    model_tabs.ple_reader_ligar(sys.modules[__name__])
    model_tabs.token_experts_ligar(sys.modules[__name__])
    model_tabs.layer_twins_ligar(sys.modules[__name__])
    model_tabs.retention_map_ligar(sys.modules[__name__])
    model_tabs.model_manual_ligar(sys.modules[__name__])
    model_tabs.architecture_3d_ligar(sys.modules[__name__])
    ThreadingHTTPServer(('0.0.0.0', PORTA), Pedido).serve_forever()
