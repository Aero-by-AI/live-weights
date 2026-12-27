#!/usr/bin/env python3
"""Card generator: for each tensor type without a card, finds where the engine code uses it, asks an AI model for the draft and checks it.

  python card_writer.py MODELO.gguf PASTA_DO_CODIGO                 writes the draft of every type without a card to geradas.json
      --tipo attn_norm         only this type (can be repeated)
      --api URL                server in the OpenAI format (default http://127.0.0.1:8091)
      --so-codigo              shows the excerpts found and calls no model
      --saida ARQUIVO          where to write (default geradas.json, next to this program)

What the check guarantees: every field cites lines that exist in the code, with the right text, and the calculation cites a line that uses the tensor.
What it does NOT guarantee: that the explanation is right. That is why every card starts as "rascunho" (draft), and only a person approves it.
Uses only the standard library. Never writes to the engine code or to the model."""
import json, os, re, struct, sys, time, urllib.request

EXT = ('.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hip', '.cu', '.cuh', '.metal', '.m', '.mm', '.comp', '.py', '.rs', '.go')
FORA = re.compile(r'^(\.|build|tests?$|testing$|docs?$|third_party$|vendor$|node_modules$|bench|examples?$|__pycache__$|venv)')
TESTE = re.compile(r'(^|[_\-.])tests?([_\-.]|$)')
MAX_ARQ, MAX_BYTES, MAX_LINHAS, TODOS_ATE = 20000, 3 << 20, 600, 60
TIPOS = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 20: 'IQ4_NL', 23: 'IQ4_XS', 30: 'BF16'}
FAMILIAS = ('Atenção', 'FFN denso', 'MoE', 'SSM (recorrente)', 'Apoio')
MEXE = ('a escala (multiplicar a peça inteira)', 'o valor direto')
CAMPOS = ('le', 'escreve', 'pegada', 'conta', 'esperado', 'cuidado')


class SemCodigo(ValueError):
    """No code shows the tensor's role: no model is called."""


# ---------------------------------------------------------------- the model

def cabecalho(arq):
    """({key: simple value}, [[tensor, type, sizes]]) of a GGUF file. Lists and long texts in the header are skipped."""
    fixo = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    with open(arq, 'rb') as f:
        def n(t):
            return struct.unpack('<' + t, f.read(struct.calcsize(t)))[0]

        def texto():
            t = n('Q')
            if t >= 1 << 26:
                raise ValueError('cabeçalho estranho')
            return f.read(t).decode('utf-8', 'replace')

        def valor(t):
            if t == 8:
                return texto()
            if t != 9:
                return n(fixo[t])
            de, quantos = n('I'), n('Q')
            if de in fixo:
                f.seek(quantos * struct.calcsize(fixo[de]), 1)
            else:
                for _ in range(quantos):
                    if de == 8:
                        f.seek(n('Q'), 1)
                    else:
                        valor(de)
        if f.read(4) != b'GGUF':
            raise ValueError('the file is not GGUF')
        n('I')
        nt, nk, meta, ts = n('Q'), n('Q'), {}, []
        for _ in range(nk):
            k = texto()
            meta[k] = valor(n('I'))
        for _ in range(nt):
            nome, dims = texto(), [n('Q') for _ in range(n('I'))]
            t = n('I')
            n('Q')
            ts.append([nome, TIPOS.get(t, f'tipo {t}'), dims])
    return meta, ts


def tipo_de(nome):
    return re.sub(r'\.weight$', '', re.sub(r'^blk\.\d+\.', '', nome))


# ---------------------------------------------------------------- the engine code

class Codigo:
    """The code files of a folder, read once."""

    def __init__(self, raiz):
        self.raiz = os.path.abspath(os.path.expanduser(raiz))
        if not os.path.isdir(self.raiz):
            raise SemCodigo('Esta pasta não existe nesta máquina.')
        self.arqs, self._chama, self._defs, self._por = {}, {}, None, None
        for d, ds, fs in os.walk(self.raiz):
            ds[:] = sorted(x for x in ds if not FORA.match(x.lower()))
            for a in sorted(fs):
                c = os.path.join(d, a)
                if not a.lower().endswith(EXT) or TESTE.search(a.lower()) or os.path.islink(c) or os.path.getsize(c) > MAX_BYTES:
                    continue
                if len(self.arqs) >= MAX_ARQ:
                    raise SemCodigo('Pasta grande demais: aponte a pasta do motor.')
                with open(c, encoding='utf-8', errors='replace') as f:
                    self.arqs[os.path.relpath(c, self.raiz).replace(os.sep, '/')] = f.read().split('\n')
        if not self.arqs:
            raise SemCodigo('Não há código nesta pasta.')

    def da_arquitetura(self, arq):
        """[(files, warning)], from the most certain to the broadest: the name in the path, the name cited in the code, the whole folder if it is small."""
        limpo = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())
        a, sai = limpo(arq), []
        partes = {p: [limpo(re.sub(r'[_-](model|engine|kernels)$', '', re.sub(r'\.\w+$', '', x))) for x in p.split('/')] for p in self.arqs}
        nome = [p for p, xs in partes.items() if a in xs]
        cita = re.compile(r'^(?!\s*(?://|#(?!\s*define)|/?\*))(?:(?!//).)*["\']' + re.escape(arq) + r'["\']', re.M)     # a mention in a comment does not count
        pastas = {os.path.dirname(p) for p, ls in self.arqs.items() if cita.search('\n'.join(ls))} - {''}
        perto = [p for p in self.arqs if any(p.startswith(d + '/') for d in pastas)]
        if nome:
            sai.append((nome, ''))
        if perto:
            sai.append((sorted(set(nome) | set(perto)), ''))
        if not sai and len(self.arqs) <= TODOS_ATE:
            sai.append((list(self.arqs), f'O código apontado não cita a arquitetura {arq}.'))
        return sai

    def funcao(self, p, i):
        """(start, end) of the function around line i, or a 14-line window if it cannot be determined."""
        ls = self.arqs[p]
        py = p.endswith('.py')
        abre = (lambda l: re.match(r'\s*(async )?def ', l)) if py else (lambda l: re.match(r'[A-Za-z_]', l) and '(' in l and not l.rstrip().endswith(';'))
        a = i
        while a > 0 and not abre(ls[a]):
            if not py and ls[a].startswith('}') and a != i:
                return max(0, i - 14), min(len(ls) - 1, i + 14)
            a -= 1
        if not abre(ls[a]):
            return max(0, i - 14), min(len(ls) - 1, i + 14)
        b = a + 1
        if py:
            rec = len(ls[a]) - len(ls[a].lstrip())
            while b < len(ls) and (not ls[b].strip() or len(ls[b]) - len(ls[b].lstrip()) > rec):
                b += 1
            return a, b - 1
        while b < len(ls) and not ls[b].startswith('}'):
            b += 1
        return a, min(b, len(ls) - 1)

    def definicoes(self):
        """{function: [(file, line)]} of every function written at the left margin."""
        if self._defs is None:
            self._defs = {}
            for p, ls in self.arqs.items():
                for i, l in enumerate(ls):
                    m = re.match(r'\s*def (\w+)\(', l) if p.endswith('.py') else re.match(r'[A-Za-z_][\w:<>,*&\s\[\]]*?[\s*&:](\w+)\s*\(', l) if not l.rstrip().endswith(';') else None
                    if m and m[1] not in ('if', 'for', 'while', 'switch', 'return', 'sizeof') and (p.endswith('.py') or re.search(r'[{;]', ''.join(ls[i:i + 25]) + ';')[0] == '{'):      # with a ; before the { it is only a declaration
                        self._defs.setdefault(m[1], []).append((p, i))
        return self._defs

    def funcoes_de(self, p):
        """{function: [line]} of one file."""
        if self._por is None:
            self._por = {}
            for f, ds in self.definicoes().items():
                for q, i in ds:
                    self._por.setdefault(q, {}).setdefault(f, []).append(i)
        return self._por.get(p, {})

    def chamadas(self, p):
        if p not in self._chama:
            self._chama[p] = set(re.findall(r'\b([A-Za-z_]\w{2,})\s*\(', '\n'.join(self.arqs[p])))
        return self._chama[p]


def _frase(ls, i):
    """(start, text) of the statement that passes through line i, from the end of the previous statement."""
    a = i
    while a > 0 and i - a < 6 and not re.search(r'[;{}]\s*$|^\s*(//|#)|^\s*$', ls[a - 1]):
        a -= 1
    b = i
    while b < len(ls) - 1 and b - i < 8 and not re.search(r'[;{}]\s*$', ls[b]):
        b += 1
    return a, ' '.join(x.strip() for x in ls[a:b + 1])


def _nomes(cod, tipo):
    """[(file, line)] where the tensor name appears in quotes; failing that, in two pieces in the same file ("hc_attn" + "_norm")."""
    base = re.sub(r'\.(weight|bias)$', '', tipo)
    lit = lambda x, antes: re.compile(r'"(?:[^"\n]*[.}])?' + re.escape(x) + r'(?:\.(?:weight|bias|%s|\{\}))?"' if antes else r'"' + re.escape(x) + r'(?:\.(?:weight|bias))?"')
    inteiro = lit(base, True)
    sai = [(p, i) for p, ls in cod.arqs.items() for i, l in enumerate(ls) if base in l and inteiro.search(l.replace("'", '"'))]
    if sai:
        return sai
    for m in reversed(list(re.finditer(r'[_.]', base))):
        a, b = lit(base[:m.start()], True), lit(base[m.start():], False)
        for p, ls in cod.arqs.items():
            xs, ys = [i for i, l in enumerate(ls) if a.search(l)], [i for i, l in enumerate(ls) if b.search(l)]
            if xs and ys:
                sai += [(p, i) for i in ys]
        if sai:
            break
    return sai


def _campos(cod, p, i, simbolo):
    """The names the code gives to the tensor loaded at line i: the field to the left of the =; if it is a loose variable, the fields made from it."""
    ls = cod.arqs[p]
    a, t = _frase(ls, i)
    m = re.match(r'\s*(?:const |auto |static )*(?:[\w:<>]+[&*]?\s+)?((?:[\w\]\[]+(?:\.|->))*)(\w+)\s*=[^=]', t)
    if m and m[1]:
        return {m[2]}
    if m:
        ini, fim = cod.funcao(p, i)
        acha = re.compile(r'(?:\.|->)(\w+)\s*=[^=].*\b' + re.escape(m[2]) + r'\b')
        feitos = {x[1] for j in range(a, fim + 1) for x in [acha.search(_frase(ls, j)[1])] if x and re.search(r'\b' + re.escape(m[2]) + r'\b', ls[j])}
        return feitos or ({m[2]} if re.match(r'\s*\w+\s*=', t) else set())                         # member written without a dot inside its own class
    depois = t[t.find(simbolo) + len(simbolo):] if simbolo in t else ''
    m = re.search(r'&\s*\w+(?:\.|->)(\w+)', depois)
    return {m[1]} if m else set()


def _argumentos(t, ini):
    """The arguments of the list that opens at t[ini] ( ( or { ): [(start, text)]."""
    fundo, sai, a = 0, [], ini + 1
    for k in range(ini, len(t)):
        if t[k] in '([{':
            fundo += 1
        elif t[k] in ')]}':
            fundo -= 1
            if not fundo:
                return sai + [(a, t[a:k])]
        elif t[k] == ',' and fundo == 1:
            sai.append((a, t[a:k]))
            a = k + 1
    return sai + [(a, t[a:])]


def _assinatura(cod, p, i):
    """[name of each parameter] of the function defined at line i, and the signature text."""
    t = ' '.join(x.strip() for x in cod.arqs[p][i:i + 25])
    k = t.find('(', re.search(r'\w+\s*\(', t).end() - 1)
    xs = _argumentos(t, k)
    fim = xs[-1][0] + len(xs[-1][1])
    if p.endswith('.py'):
        return [re.match(r'\s*\*{0,2}(\w*)', x)[1] for _, x in xs if x.strip() not in ('self', '')], t[:fim]
    return [(re.findall(r'\w+', re.sub(r'=.*|\[.*', '', x)) or [''])[-1] for _, x in xs], t[:fim]


def _segue(cod, dentro, diretos):
    """The lines where the tensor acts, following the thread from where its field appears: local variable, function parameter, struct field."""
    fila, vistos, sai = [(p, i, acha, 0) for p, i, acha in diretos], set(), []
    while fila and len(sai) < 60:
        p, i, acha, fundo = fila.pop(0)
        if (p, i, acha) in vistos:
            continue
        vistos.add((p, i, acha))
        ls, novos = cod.arqs[p], []
        a, t = _frase(ls, i)
        if (p, i) not in sai:
            sai.append((p, i))
        if fundo >= 3 or not re.search(acha, t):
            continue
        ini, fim = cod.funcao(p, i)
        pos = re.search(acha, t).start()
        m = re.match(r'\s*(?:const |static |constexpr )*(?:auto|float|double|[\w:]+(?:<[^=]*>)?)\s*[*&]*\s*(\w+)\s*=[^=]', t)
        if m and pos > m.end(1) and not re.match(r'\s*return\b', t):                               # variavel local
            novos += [(p, j, r'\b' + m[1] + r'\b') for j in range(i + 1, fim + 1) if re.search(r'\b' + m[1] + r'\b', ls[j])]
        d = re.search(r'\.(\w+)\s*=\s*[^=,]*$', ls[i][:m2.start()] if (m2 := re.search(acha, ls[i])) else '')
        if d and re.match(r'\s*\.\w+\s*=', ls[i]):                                                  # {.a = x.field}: follows .a in the files of the same name
            raiz, usa = re.sub(r'\.\w+$', '', p), r'(?:\.|->)' + d[1] + r'\b(?!\s*=[^=])'
            novos += [(q, j, usa) for q in cod.arqs if re.sub(r'\.\w+$', '', q) == raiz for j, l in enumerate(cod.arqs[q]) if (q, j) != (p, i) and re.search(usa, l) and '.empty()' not in l]
        for m in re.finditer(r'(?!return\b|new\b|const\b)\b([A-Za-z_]\w*)\s*(?:\w+\s*)?([({])', t):                                # function or struct argument
            xs = _argumentos(t, m.end() - 1)
            k = next((k for k, (c, x) in enumerate(xs) if c <= pos < c + len(x)), None)
            if k is None or m[1] in ('if', 'for', 'while', 'switch', 'return', 'static_cast', 'sizeof'):
                continue
            if m[2] == '{':
                c = next((_estrutura(cod, q, j) for q in dentro for j, l in enumerate(cod.arqs[q]) if re.match(r'\s*struct ' + m[1] + r'\b[^;]*$', l)), [])
                if k < len(c):
                    for q in dentro:
                        for f, ds in cod.funcoes_de(q).items():
                            for j in ds:
                                if re.search(r'\b' + m[1] + r'\b', _assinatura(cod, q, j)[1]):
                                    novos += [(q, x, r'(?:\.|->)' + c[k] + r'\b') for x in range(j, cod.funcao(q, j)[1] + 1) if re.search(r'(?:\.|->)' + c[k] + r'\b', cod.arqs[q][x])]
            else:
                ds = sorted((d for d in cod.definicoes().get(m[1], ()) if d[0] in dentro or not d[0].endswith('.hip')), key=lambda d: (_placa(d[0]), d[0] != p, d))
                for q, j in ds[:1]:
                    ps, _ = _assinatura(cod, q, j)
                    if k < len(ps) and len(ps[k]) > 0 and m[1] != 'MatVec':
                        corpo = next((x for x in range(j, len(cod.arqs[q])) if '{' in cod.arqs[q][x] or cod.arqs[q][x].rstrip().endswith(':')), j)
                        novos += [(q, x, r'\b' + re.escape(ps[k]) + r'\b') for x in range(corpo + 1, cod.funcao(q, j)[1] + 1) if re.search(r'\b' + re.escape(ps[k]) + r'\b', cod.arqs[q][x])]
        for n in novos[:14]:
            fila.append((*n, fundo + 1))
    return sai


def _estrutura(cod, p, i):
    """The fields of a struct, in order."""
    sai = []
    for l in cod.arqs[p][i + 1:i + 60]:
        if re.match(r'\s*\}', l):
            break
        m = re.match(r'\s*[\w:<>,*& ]+[\s*&](\w+)\s*(?:=[^;]*|\{[^;]*\})?;', l)
        if m:
            sai.append(m[1])
    return sai


def _placa(p):
    """Code written for the GPU, for packing or for the draft model: only used when there is no code written to be read."""
    return bool(re.search(r'(^|[/_.])(hip|rocm|cuda|metal|vulkan|sycl|npu|kernels?|dflash\d*|mtp|draft|lora|loader|convert\w*|conversion|quant\w*)([/_.]|$)', p.lower()))


def procura(cod, arquitetura, tipo):
    """{'carga': [(file, line)], 'usos': [...], 'campos': [...], 'aviso': ''}: where the tensor is loaded and where it enters the calculation."""
    citas = _nomes(cod, tipo)
    if not citas:
        raise SemCodigo(f'O nome {tipo} não aparece no código desta pasta.')
    grupos = cod.da_arquitetura(arquitetura)
    if not grupos:
        raise SemCodigo(f'Não achei o código da arquitetura {arquitetura} nesta pasta.')
    simbolos = {}                                                       # llama.cpp: { LLM_TENSOR_ATTN_NORM, "blk.%d.attn_norm" } and after that only the symbol
    for p, i in citas:
        for s in re.findall(r'\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+){2,}\b', cod.arqs[p][i]):
            simbolos.setdefault(s, []).append((p, i))
    acha = re.compile(r'\b(' + '|'.join(map(re.escape, simbolos)) + r')\b') if simbolos else None
    for arqs, aviso in grupos:
        dentro, ajuda = set(arqs), {}                                    # help: the common functions the architecture code calls, {file: [(start, end)]}
        for f in set().union(*(cod.chamadas(p) for p in arqs)):
            ds = cod.definicoes().get(f, ())
            if ds and not any(p in dentro for p, _ in ds):               # defined right there: those with the same name in other architectures do not matter
                junto = {p: max((len(os.path.commonprefix([p.split('/')[:-1], q.split('/')[:-1]])) for q in arqs if q.endswith('.py') == p.endswith('.py')), default=-1) for p, _ in ds}
                for p, j in ds:
                    if junto[p] == max(junto.values()) >= 0:
                        ajuda.setdefault(p, []).append(cod.funcao(p, j))
        vale = lambda p, i: p in dentro or any(a <= i <= b for a, b in ajuda.get(p, ()))
        carga = [(p, i, '"') for p, i in citas if p in dentro]
        if acha:
            por = [(p, i, m[1]) for p, ls in cod.arqs.items() for i, l in enumerate(ls) for m in [acha.search(l)] if m and (p, i) not in simbolos[m[1]]]
            carga += [x for x in por if x[0] in dentro] or [x for x in por if vale(x[0], x[1])]
        campos = set().union(*(_campos(cod, *c) for c in carga)) if carga else set()
        if not campos:
            continue
        usa = re.compile(r'(?:\.|->)(' + '|'.join(map(re.escape, sorted(campos))) + r')\b(?!\s*=[^=])')
        ja = {(p, j) for p, i, _ in carga for j in range(_frase(cod.arqs[p], i)[0], i + 3)}
        cru = [(p, i) for p, ls in cod.arqs.items() for i, l in enumerate(ls) if usa.search(l) and (p, i) not in ja and not l.lstrip().startswith(('//', '#', '*'))]
        serve = lambda x: not re.search(r'\bcreate_tensor|[Vv]alidate\w*\(|\bremap\(|\bsupported\(|\bPack\w*\(|== ?nullptr', _frase(cod.arqs[x[0]], x[1])[1]) and not re.search(r'\.empty\(\)', cod.arqs[x[0]][x[1]])
        usos = [x for x in cru if x[0] in dentro and serve(x)] or [x for x in cru if x[0] not in dentro and vale(*x) and serve(x)]
        usos = [x for x in usos if not _placa(x[0])] or usos
        if usos:
            return {'carga': [(p, i) for p, i, _ in carga], 'usos': _segue(cod, dentro, [(p, i, usa.pattern) for p, i in usos]), 'diretos': usos, 'dentro': dentro, 'campos': sorted(campos), 'aviso': aviso}
    raise SemCodigo(f'Achei o nome {tipo}, mas não a conta que o usa na arquitetura {arquitetura}.')


def trechos(cod, achado):
    """[{'letra', 'arquivo', 'linhas': {number: text}}] to show the model: the calculation around each use, the load and the functions called there."""
    quer, total = {}, 0

    def poe(p, a, b):
        nonlocal total
        ls = cod.arqs[p]
        novas = [i for i in range(max(0, a), min(len(ls), b + 1)) if i not in quer.get(p, ())]
        if total + len(novas) > MAX_LINHAS:
            return False
        quer.setdefault(p, set()).update(novas)
        total += len(novas)
        return True
    ordem = lambda x: (_placa(x[0]), 'reference' not in x[0], not x[0].endswith(('.cpp', '.cc', '.c', '.py', '.rs')), x)     # the calculation written to be read before the one written for the GPU
    usos = sorted(achado['diretos'], key=ordem)[:12] + sorted((x for x in achado['usos'] if x not in achado['diretos']), key=ordem)[:24]
    chama = {}
    for p, i in usos:
        a, b = cod.funcao(p, i)
        if b - a > 90:
            a, b = max(a, i - 14), min(b, i + 30)
        poe(p, a, b)
        for j in range(i, min(len(cod.arqs[p]), i + 8)):
            for f in re.findall(r'\b([A-Za-z_]\w{2,})\s*\(', cod.arqs[p][j]):
                chama.setdefault(f, p)
    for p, i in achado['carga'][:4]:
        poe(p, i - 2, i + 3)
    donas = dict.fromkeys((p, cod.funcao(p, i)[0]) for p, i in usos)                           # the function's caller: that is where you see where the output goes
    for p, a in list(donas)[:3]:
        f = next((n for n, xs in cod.funcoes_de(p).items() if a in xs), None)
        if f:
            onde = sorted(((q, j) for q in cod.arqs if f in cod.chamadas(q) for j, l in enumerate(cod.arqs[q]) if re.search(r'\b' + f + r'\s*\(', l) and (q, j) != (p, a) and re.match(r'\s', l)), key=lambda x: (x[0] not in achado['dentro'], x[0] != p, ordem(x)))
            for q, j in onde[:2]:
                poe(q, j - 5, j + 12)
                for k in range(j, min(len(cod.arqs[q]), j + 9)):
                    for g in re.findall(r'\b([A-Za-z_]\w{2,})\s*\(', cod.arqs[q][k]):
                        chama.setdefault(g, q)
    feitas, perto = 0, {p for p, _ in achado['diretos']}
    for f, p in chama.items():
        ds = sorted(cod.definicoes().get(f, ()), key=lambda d: (d[0] != p, os.path.commonprefix([d[0], p]) == '', d))
        if ds and feitas < 9 and not re.match(r'(static_cast|sizeof|cb|GGML_ASSERT)$', f):
            a, b = cod.funcao(*ds[0])
            feitas += poe(ds[0][0], a, min(b, a + 45))
    for p, a in donas:                                                                         # there is room left: the whole function, to see what is done with the result
        if not _placa(p) or all(_placa(q) for q, _ in donas):
            poe(p, a, cod.funcao(p, a)[1])
    return [{'letra': chr(65 + k) if k < 26 else 'Z' + str(k), 'arquivo': p, 'linhas': {i + 1: cod.arqs[p][i] for i in sorted(quer[p])}} for k, p in enumerate(sorted(quer, key=lambda p: (p not in perto, ordem((p, 0)))))]


def mostra(ts):
    sai = []
    for t in ts:
        sai.append(f'=== {t["letra"]}: {t["arquivo"]}')
        antes = None
        for n, l in t['linhas'].items():
            if antes and n != antes + 1:
                sai.append('...')
            sai.append(f'{t["letra"]}{n}| {l}')
            antes = n
    return '\n'.join(sai)


# ---------------------------------------------------------------- o rascunho

PEDIDO = """Você vai escrever a ficha de um tipo de tensor de um modelo de linguagem, lendo só o código do motor que está abaixo.

Tensor: {tipo}
Arquitetura: {arq}
Tamanho neste modelo: {dims}
No código ele se chama: {campos}
Linhas em que ele entra na conta: {usos}

Regras:
- Diga só o que o código mostra. Não use o que você lembra de outros modelos.
- Cada campo cita as linhas que o sustentam: "linha" é a etiqueta (letra e número) e "trecho" é o texto da linha, copiado como está.
- "conta" tem de citar ao menos uma das linhas em que o tensor entra na conta.
- "esperado" é dedução da conta. Nunca diga que algo foi medido ou testado, e não dê porcentagens.
- O que o código não mostra vai para "nao_confirmado", em frases curtas. Se tudo está mostrado, deixe a lista vazia.
- Frases curtas e simples, em {lingua}. "nome" tem no máximo 6 palavras e diz o papel, não o nome técnico.
- "vetor principal" é o que corre de camada em camada e soma a saída de cada bloco.

Valores fixos, sempre escritos em português como estão aqui:
- "familia": {familias}
- "no_vetor": "sim" se o resultado da conta em que ele entra é somado direto ao vetor principal; senão "não"
- "tipo" de "pegada" (o que fica guardado de uma palavra para a outra): {pegadas}
- "mexe_em": {mexe}

Exemplo do formato, de outro tensor (as etiquetas dele não valem aqui):
{exemplo}

Código:
{codigo}

Responda só com o objeto JSON."""

EXEMPLO = {
    'nome': 'Porta da transformação', 'familia': 'FFN denso', 'le': {'texto': 'A entrada do bloco, já normalizada.', 'fontes': [{'linha': 'A10', 'trecho': 'MatVec(l.gate, x, g);'}]},
    'escreve': {'no_vetor': 'não', 'texto': 'Decide quais neurônios acendem.', 'fontes': [{'linha': 'A12', 'trecho': 'h[i] = Silu(g[i]) * u[i];'}]},
    'pegada': {'tipo': 'nenhuma', 'texto': 'Não guarda nada por conta própria.', 'fontes': [{'linha': 'A10', 'trecho': 'MatVec(l.gate, x, g);'}]},
    'conta': {'texto': 'g = W·x\nneurônio = SiLU(g) · subida', 'fontes': [{'linha': 'A10', 'trecho': 'MatVec(l.gate, x, g);'}, {'linha': 'A12', 'trecho': 'h[i] = Silu(g[i]) * u[i];'}]},
    'esperado': {'mexe_em': MEXE[0], 'subir': 'O que está aceso acende mais.', 'descer': 'O que está aceso acende menos.', 'zerar': 'O bloco não escreve nada.', 'fontes': [{'linha': 'A12', 'trecho': 'h[i] = Silu(g[i]) * u[i];'}]},
    'cuidado': {'texto': 'Inverter o sinal não inverte o efeito: a SiLU deixa passar pouco do lado negativo.', 'fontes': [{'linha': 'A12', 'trecho': 'h[i] = Silu(g[i]) * u[i];'}]}, 'nao_confirmado': []}


def pedido(tipo, arq, dims, achado, ts, pegadas, lingua='pt'):
    letra = {t['arquivo']: t for t in ts}
    usos = [f'{letra[p]["letra"]}{i + 1}' for p, i in achado['usos'] if p in letra and i + 1 in letra[p]['linhas']]
    return PEDIDO.format(tipo=tipo, arq=arq, dims=' x '.join(map(str, dims)), campos=', '.join(achado['campos']), usos=', '.join(usos), lingua={'en': 'inglês (English)'}.get(lingua, 'português do Brasil'),
                         familias=' | '.join(FAMILIAS), pegadas=' | '.join(pegadas), mexe=' | '.join(MEXE), exemplo=json.dumps(EXEMPLO, ensure_ascii=False), codigo=mostra(ts)), set(usos)


def _objeto(t):
    """The JSON object of the answer: the first { that opens an object with "nome"."""
    for m in re.finditer(r'\{', t):
        try:
            q = json.JSONDecoder(strict=False).raw_decode(t[m.start():])[0]
        except ValueError:
            continue
        if isinstance(q, dict) and 'nome' in q:
            return q
    raise ValueError('a resposta não traz o objeto JSON pedido')


def confere(q, ts, usos, pegadas, nomes=()):
    """(card, sources, errors). The card is only valid with empty errors. fontes: [{arquivo, linha, trecho}], with trecho (the excerpt) taken from the file and not from the answer."""
    linhas = {f'{t["letra"]}{n}': (t['arquivo'], n, l.strip()) for t in ts for n, l in t['linhas'].items()}
    junto = lambda s: re.sub(r'\s+', '', str(s))
    erros, fontes, f = [], [], {}

    def texto(onde, x, teto=260):
        if not isinstance(x, str) or not x.strip():
            erros.append(f'{onde}: falta o texto')
            return ''
        if len(x) > teto:
            erros.append(f'{onde}: texto longo demais ({len(x)} letras; o limite é {teto})')
        if re.search(r'\bmedid[oa]s?\b|\bmedimos\b|\btestad[oa]s?\b|\bmeasured\b|\btested\b|\d\s?%', x, re.I):
            erros.append(f'{onde}: fala em medida ou porcentagem, e nada foi medido')
        return x.strip()

    def escolha(onde, x, opcoes):
        if x not in opcoes:
            erros.append(f'{onde}: "{x}" não é uma das opções: {" | ".join(opcoes)}')
        return x

    f['nome'], f['familia'] = texto('nome', q.get('nome'), 60), escolha('familia', q.get('familia'), FAMILIAS)
    if f['nome'].lower() in {n.lower() for n in nomes}:
        erros.append(f'nome: "{f["nome"]}" já é o nome de outra peça')
    for k in CAMPOS:
        x = q.get(k)
        if not isinstance(x, dict):
            erros.append(f'{k}: falta o campo')
            continue
        c = f[k] = {}
        if k == 'escreve':
            c['no_vetor'] = escolha('escreve.no_vetor', x.get('no_vetor'), ('sim', 'não'))
        if k == 'pegada':
            c['tipo'] = escolha('pegada.tipo', x.get('tipo'), pegadas)
        if k == 'esperado':
            c['mexe_em'] = escolha('esperado.mexe_em', x.get('mexe_em'), MEXE)
            for y in ('subir', 'descer', 'zerar'):
                c[y] = texto(f'esperado.{y}', x.get(y))
            c['base'] = 'deduzido da conta'
        else:
            c['texto'] = texto(k, x.get('texto'), 400 if k == 'conta' else 260)
        c['fonte'], certas = [], []
        for s in x.get('fontes') if isinstance(x.get('fontes'), list) else []:
            s = s if isinstance(s, dict) else {}
            l, tr = linhas.get(str(s.get('linha', '')).strip().rstrip('|')), junto(s.get('trecho', ''))
            if l is None:
                erros.append(f'{k}: a linha {s.get("linha")} não está no código mostrado')
            elif len(tr) < 4 or tr not in junto(l[2]):
                erros.append(f'{k}: o trecho citado em {s["linha"]} não é o que está escrito lá')
            else:
                certas.append(str(s['linha']).strip().rstrip('|'))
                fonte = {'arquivo': l[0], 'linha': l[1], 'trecho': l[2]}
                if fonte not in fontes:
                    fontes.append(fonte)
                c['fonte'].append(fontes.index(fonte))
        if not certas:
            erros.append(f'{k}: nenhuma linha do código sustenta este campo')
        elif k == 'conta' and not usos & set(certas):
            erros.append(f'conta: nenhuma das linhas citadas usa o tensor; ele entra em {", ".join(sorted(usos))}')
    nc = q.get('nao_confirmado')
    f['nao_confirmado'] = [texto('nao_confirmado', x) for x in nc] if isinstance(nc, list) else erros.append('nao_confirmado: tem de ser uma lista') or []
    return f, fontes, erros


def gera(cod, arq, tipo, dims, ouve, pegadas, nomes=(), lingua='pt', passo=lambda t: None):
    """The draft of one type: {'estado': 'rascunho'|'recusada', 'ficha', 'fontes', 'erros', ...}. ouve(messages) -> model text. Two attempts at most."""
    passo('procurando no código')
    achado = procura(cod, arq, tipo)
    ts = trechos(cod, achado)
    texto, usos = pedido(tipo, arq, dims, achado, ts, pegadas, lingua)
    msgs = [{'role': 'user', 'content': texto}]
    for vez in (1, 2):
        passo('escrevendo o rascunho' if vez == 1 else 'corrigindo o rascunho')
        r = ouve(msgs)
        passo('conferindo as linhas citadas')
        try:
            f, fontes, erros = confere(_objeto(r), ts, usos, pegadas, nomes)
        except ValueError as e:
            f, fontes, erros = None, [], [str(e)]
        if not erros:
            if achado['aviso']:
                f['nao_confirmado'].insert(0, achado['aviso'])
            break
        msgs = [msgs[0], {'role': 'assistant', 'content': r}, {'role': 'user', 'content': 'A conferência recusou a ficha:\n- ' + '\n- '.join(erros[:20]) + '\nEscreva o objeto JSON inteiro de novo, com isso corrigido.'}]
    return {'estado': 'recusada' if erros else 'rascunho', 'tipo': tipo, 'arquitetura': arq, 'pasta': cod.raiz, 'lingua': lingua, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'tentativas': vez,
            'ficha': None if erros else f, 'fontes': fontes if not erros else [], 'erros': erros[:20]}


def mudou(g):
    """The sources of a generated card that are no longer in the code as they were cited."""
    ruins, lido = [], {}
    for x in g['fontes']:
        try:
            if x['arquivo'] not in lido:
                with open(os.path.join(g['pasta'], x['arquivo']), encoding='utf-8', errors='replace') as f:
                    lido[x['arquivo']] = f.read().split('\n')
            if lido[x['arquivo']][x['linha'] - 1].strip() == x['trecho']:
                continue
        except (OSError, IndexError):
            pass
        ruins.append(f'{x["arquivo"]}:{x["linha"]}')
    return ruins


def ouve_api(api, para=lambda: None):
    """An ouve() that talks to a server in the OpenAI format, word by word. para() is called at each chunk: if it raises an error, the request is canceled."""
    modelo = []

    def ouve(msgs):
        if not modelo:
            with urllib.request.urlopen(api + '/v1/models', timeout=10) as r:
                modelo.append(json.load(r)['data'][0]['id'])
        corpo = {'model': modelo[0], 'messages': msgs, 'temperature': 0, 'seed': 7, 'max_tokens': 12000, 'reasoning_effort': 'medium', 'stream': True}
        t = ''
        with urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(), {'Content-Type': 'application/json'}), timeout=300) as r:
            for l in r:
                para()
                if l.startswith(b'data: {'):
                    c = json.loads(l[6:])
                    if 'error' in c:
                        raise RuntimeError(str(c['error'])[:200])
                    t += ''.join((x.get('delta') or {}).get('content') or '' for x in c.get('choices') or [])
        return t
    ouve.modelo = modelo
    return ouve


def faltam(cards, geradas, arq, tensores):
    """{type: sizes} of this model's types without a card valid for the architecture: neither written nor generated."""
    sai = {}
    for nome, _, dims in tensores:
        t = tipo_de(nome)
        c = cards['fichas'].get(t)
        if t not in sai and t not in cards['junções'] and not (c and arq in c['conferida_em']) and geradas.get(f'{arq}|{t}', {}).get('estado') not in ('rascunho', 'aprovada'):
            sai[t] = dims
    return sai


def pegadas_de(cards):
    return sorted({c['pegada']['tipo'] for c in cards['fichas'].values()}, key=lambda x: (x != 'nenhuma', x))


def le_geradas(arq):
    try:
        with open(arq, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def grava_geradas(arq, g):
    with open(arq + '.tmp', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(g, f, ensure_ascii=False, indent=1)
    os.replace(arq + '.tmp', arq)


def main():
    import argparse
    aqui = os.path.dirname(os.path.abspath(__file__))
    a = argparse.ArgumentParser(description='Escreve o rascunho das fichas que faltam.')
    a.add_argument('modelo')
    a.add_argument('pasta')
    a.add_argument('--tipo', action='append')
    a.add_argument('--api', default='http://127.0.0.1:8091')
    a.add_argument('--so-codigo', action='store_true')
    a.add_argument('--lingua', choices=('pt', 'en'), default='pt')
    a.add_argument('--saida', default=os.path.join(aqui, 'geradas.json'))
    a = a.parse_args()
    with open(os.path.join(aqui, 'cards.json'), encoding='utf-8') as f:
        cards = json.load(f)
    meta, ts = cabecalho(a.modelo)
    arq, geradas = meta.get('general.architecture') or '', le_geradas(a.saida)
    todos = {tipo_de(n): d for n, _, d in ts}
    quer = {t: todos[t] for t in a.tipo if t in todos} if a.tipo else faltam(cards, geradas, arq, ts)
    print(f'{arq}: {len(quer)} tipos para escrever: {", ".join(quer) or "nenhum"}')
    cod, ouve, ruins = Codigo(a.pasta), ouve_api(a.api.rstrip('/')), 0
    for t, d in quer.items():
        try:
            if a.so_codigo:
                x = procura(cod, arq, t)
                print(f'\n##### {t} · no código: {", ".join(x["campos"])}\n' + mostra(trechos(cod, x)))
                continue
            g = gera(cod, arq, t, d, ouve, pegadas_de(cards), [c['nome'] for k, c in cards['fichas'].items() if k != t], a.lingua)
            g['escrita_por'] = ouve.modelo[0]
        except SemCodigo as e:
            print(f'{t}: {e}')
            ruins += 1
            continue
        geradas = {**le_geradas(a.saida), f'{arq}|{t}': g}
        grava_geradas(a.saida, geradas)
        print(f'{t}: {g["estado"]}' + (f' · {g["ficha"]["nome"]}' if g['ficha'] else ' · ' + '; '.join(g['erros'][:3])))
        ruins += g['estado'] == 'recusada'
    return 1 if ruins else 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())
