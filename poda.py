"""Neural pruning (22/12): pruning profiles for arithmetic. Each profile is a list of parts (whole tensors) that can be
zeroed without the sums of a given level losing accuracy. Found by exp_area/corte2.py: it zeroes one part at a time and keeps
the cut only if the training sums stay exact; checked afterwards with 20 new sums per level and 10 general questions.
Here a profile is switched on and off with one click (zeroing = scale 0; switching off = restore from the file). Only one profile at a time."""
import json
import os
import re
import threading
import time

import pesos_vivo as pv
import troca

SRV = None
AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'poda')
ARQ = os.path.join(PASTA, 'perfis.json')
ORIGEM = os.path.join(AQUI, 'exp_area', 'corte2.json')
NOTA = 'poda: '
FAMILIAS = [('attn_output', 'Attention'), ('ssm_out', 'State block'), ('ffn_down_shexp', 'Shared expert'),
            ('hc_ffn_up', 'Memory adapter'), ('hc_attn_up', 'Attention adapter'), ('ffn_down_exps', 'Experts (512 per layer)')]
NIVEIS = [['1', 'Small additions', '9 + 22'], ['2', 'Subtraction and times tables', '7 × 3'], ['3', 'Three digits', '971 − 202'],
          ['4', 'Two-digit multiplication and division', '97 × 93'], ['5', 'Large and mixed sums', '7539 + 1559']]
# The keys must match the profile labels written by exp_area/corte2.py.
NOMES = {'ate nivel 5': ['leve', 'Light pruning', 'Keeps all the sums, even the large ones, and general knowledge.'],
         'ate nivel 3': ['media', 'Medium pruning', 'Keeps the simple sums; those with three digits or more start to fail.'],
         'so nivel 1': ['forte', 'Heavy pruning', 'Only small additions and times tables survive; the rest of the model breaks.']}


def _carrega():
    os.makedirs(PASTA, exist_ok=True)
    try:
        return json.load(open(ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        pass
    o = json.load(open(ORIGEM, encoding='utf-8'))
    d = {'total': o['total'], 'medido': o['inicio'], 'perfis': []}
    for chave, (pid, nome, faz) in NOMES.items():
        p = o['perfis'][chave]
        d['perfis'].append({'id': pid, 'nome': nome, 'faz': faz, 'cortes': p['cortes'], 'novas': p['novas'], 'gerais': p['gerais']})
    json.dump(d, open(ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(ARQ + '.tmp', ARQ)
    return d


def _editados():
    with SRV.TRAVA:
        return dict(SRV.sessao().est['editados'])


def _podados(ed=None):
    ed = _editados() if ed is None else ed
    return {n for n, v in ed.items() if v and NOTA in v[-1]}


def _ligado(d, ed=None):
    pod = _podados(ed)
    for p in d['perfis']:
        if pod and pod == set(p['cortes']):
            return p['id']
    return 'parcial' if pod else ''


def _poe(pid):
    """Leaves exactly the parts of profile pid zeroed ('' = none)."""
    d = _carrega()
    alvo = set(next((p['cortes'] for p in d['perfis'] if p['id'] == pid), []))
    if pid and not alvo:
        pv.fim('Unknown profile.')
    ed = _editados()
    if alvo and any(NOTA not in v[-1] for v in ed.values() if v):
        pv.fim('There are other edited weights (swap, area, recipe or manual edit). Turn them off before pruning.')
    pod = _podados(ed)
    tira, poe = sorted(pod - alvo), sorted(alvo - pod)
    total, k = len(tira) + len(poe), 0
    for nome in tira:
        troca._passo(f'restoring {nome} ({k + 1} of {total})', 100 * k / max(1, total))
        with SRV.TRAVA:
            s = SRV.sessao()
            pv.restaurar(s, nome)
            s.salvar()
        k += 1
    for nome in poe:
        troca._passo(f'pruning {nome} ({k + 1} of {total})', 100 * k / max(1, total))
        with SRV.TRAVA:
            s = SRV.sessao()
            pv.percorrer(s, nome, None, None, lambda x: x * 0)
            s.marcar(nome, NOTA + pid)
        k += 1
    SRV._diario(evento='pruning on' if pid else 'pruning off', perfil=pid, pecas=len(alvo))


def _job(fn):
    def roda():
        with troca.FILA:
            troca.JOB.update(rodando=True, erro='', pct=0, fim='')
            try:
                fn()
                troca.JOB['fim'] = time.strftime('%H:%M:%S')
            except SystemExit as e:
                troca.JOB['erro'] = getattr(e, 'msg', None) or str(e) or 'error'
            except Exception as e:
                troca.JOB['erro'] = f'{type(e).__name__}: {e}'
            finally:
                troca.JOB['rodando'] = False
    if troca.JOB['rodando']:
        pv.fim('A job is already running; wait for it to finish.')
    troca.JOB.update(rodando=True, erro='', pct=0, passo='starting')
    threading.Thread(target=roda, daemon=True).start()
    return {'ok': True}


def r_estado(_, q):
    d = _carrega()
    ed = _editados()
    lig = _ligado(d, ed)
    perfis = []
    for p in d['perfis']:
        grade = {}
        for n in p['cortes']:
            m = re.match(r'blk\.(\d+)\.(.+)\.weight$', n)
            grade.setdefault(m.group(2), []).append(int(m.group(1)))
        perfis.append({'id': p['id'], 'nome': p['nome'], 'faz': p['faz'], 'n': len(p['cortes']), 'novas': p['novas'], 'gerais': p['gerais'],
                       'grade': grade, 'ligado': lig == p['id']})
    return {'perfis': perfis, 'total': d['total'], 'medido': d.get('medido'), 'familias': FAMILIAS, 'niveis': NIVEIS, 'ligado': lig,
            'podadas': len(_podados(ed)), 'outros': sum(1 for v in ed.values() if v and NOTA not in v[-1]), 'job': troca.JOB}


def r_ligar(_, q):
    pid = q.get('id') if q.get('ligada') else ''
    return _job(lambda: _poe(pid or ''))


def rotas():
    return {'poda_estado': r_estado, 'poda_ligar': r_ligar}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update({'poda_ligar'})
