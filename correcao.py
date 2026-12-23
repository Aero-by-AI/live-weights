"""Answer checker and statistics, a single one for the whole panel. Do not change what it calculates by default: the measurements
already saved by regras.py depend on it. The extras only apply when asked for: type 'hora' and one-sided mcnemar."""
import math
import re
import unicodedata
from functools import lru_cache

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
    def inferior(k):
        if not k:
            return 0.
        a, b = 0., 1.
        for _ in range(45):
            p = (a + b) / 2
            cauda = sum(math.comb(n, i)*p**i*(1-p)**(n-i) for i in range(k, n+1))
            if cauda < .025:
                a = p
            else:
                b = p
        return a
    return [100*(inferior(ganhos)+inferior(n-perdas)-1),
            100*(1-inferior(n-ganhos)-inferior(perdas))]
