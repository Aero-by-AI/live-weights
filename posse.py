"""Ownership of edited parts (23/12): which tab edited which tensor and which rows, in a single record.
Before writing, the tab takes ownership; if another tab already owns one of those rows, it refuses, saying which one and what to do.
Turning off gives it back. The original of any part is always the GGUF on disk: nobody keeps a private copy.

The record lives in s.est['posse'], next to 'editados', and follows it: a tensor missing from 'editados' has no owner (this covers
Restore everything and an engine that reloaded). For an edited tensor with no record (old edit, job that only measures and gives back)
the owner is deduced from the last note; failing that, it is the Editor.

Row = running row of the tensor (row + rows per block * block). Ranges (trechos) = [[first, one past the last], ...].
Everything here is called with SRV.TRAVA held."""
import copy

import numpy as np

import pesos_vivo as pv

COMO = {'Troca': 'turn off the swap in the Answer swap tab', 'Áreas': 'turn off the area in the Areas tab', 'Poda': 'turn off the pruning in the Neural pruning tab',
        'Receitas': 'turn off the recipe in the Recipes tab', 'Carga parcial': 'pull or empty that part again in the Partial load tab'}
PISTAS = (('poda: ', 'Poda'), ('receita: ', 'Receitas'), ('troca de respostas', 'Troca'), ('sonda de estado', 'Troca'), ('areas ligadas', 'Áreas'),
          ('triagem: ', 'Triagem'), ('zerado para o teste de nomes', 'Nomes'), ('teste de nomes', 'Nomes'), ('restauração pendente nas regras', 'Nomes'),
          ('caminho: ', 'Caminho'), ('entorno: ', 'Entorno'), ('carga parcial: ', 'Carga parcial'))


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
    import areas
    import troca
    if nome != troca.T or aba not in ('Troca', 'Áreas', 'Editor'):
        return {aba: _tudo(s, nome)}
    dif = diferentes(s, nome, _tudo(s, nome))
    da_troca = _comum(dif, trechos(e['alvo'] for t in troca._carrega()['trocas'] if t.get('ligada') for e in t['estados']))
    resto = _menos(dif, da_troca)
    da_area = _comum(resto, trechos(a['tok'] for a in areas._carrega()['areas'] if a.get('ligada') and a.get('pronta')))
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
            pv.fim(f'Part {nome}{onde} is already edited by {outra}. First, {COMO.get(outra, "restore that part in the Weight editor")}.')


def tomar(s, aba, nome, tr=None):
    """Checks and records. Call right before writing and marking: ownership without 'editados' does not count."""
    exigir(s, aba, nome, tr)
    dela = livro(s).get(nome, {})
    novo = _junta(dela.get(aba, []), _tudo(s, nome) if tr is None or not _linha(s, nome) else tr)
    if novo != dela.get(aba, []):
        livro(s).setdefault(nome, {})[aba] = novo
        s.salvar()


def restaurar(s, nome):
    """The whole tensor goes back to disk and has no owner."""
    pv.restaurar(s, nome)
    livro(s)


def _linha(s, nome):
    """Bytes of a row, or None if it does not fill whole quantization blocks: then the part is only taken and given back whole."""
    t = s.tensores[nome]
    linhas = t['n'] // t['dims'][0]
    return None if t['dims'][0] % pv.LEITURA.get(t['tipo'], (1, 0))[0] or t['bytes'] % linhas else t['bytes'] // linhas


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
        return tr if tr and pv.difere(s, nome) else []
    (t, end), cabe, linhas, k = s.tensor(nome), max(1, (64 << 20) // lb), [], 0
    pedacos = [[a, min(a + cabe, f)] for i, f in tr for a in range(i, f, cabe)]
    while k < len(pedacos):
        i, f = pedacos[k]
        k += 1
        while k < len(pedacos) and pedacos[k][1] - i <= cabe and (pedacos[k][0] - f) * lb <= 1 << 20:
            f = pedacos[k][1]
            k += 1
        disco = np.frombuffer(pv.amostra_disco(t, i * lb, (f - i) * lb), 'u1')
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
            restaurar(s, nome)
        return
    fora = _menos(meu if so is None else _comum(meu, so), menos)
    if not fora:
        return
    resto = _menos(meu, fora)
    if solta and not resto and len(livro(s)[nome]) == 1:             # last owner leaving: check the whole tensor against disk
        return restaurar(s, nome)
    t, end = s.tensor(nome)
    for a, b in em_bytes(s, nome, diferentes(s, nome, fora)):
        for q in range(a, b, 64 << 20):
            s.mem.gravar(end + q, pv.amostra_disco(t, q, min(64 << 20, b - q)))
    if solta:
        _guarda(s, nome, aba, resto)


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
