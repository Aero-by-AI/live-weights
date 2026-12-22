"""Injection (22/12): edits live in the memory of the loaded model and vanish when it reloads. Here a watcher notices the
new load (pid or process start time changed), waits for the model to be ready, rebuilds the address map and reapplies what was
chosen. Off by default; the choice of what to inject is kept in injecao/injecao.json."""
import json
import os
import threading
import time
import urllib.request

import areas
import pesos_vivo as pv
import poda
import receitas
import troca

SRV = None
AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'injecao')
ARQ = os.path.join(PASTA, 'injecao.json')
VIVO = {'modelo': '', 'erro': ''}


def _carrega():
    os.makedirs(PASTA, exist_ok=True)
    try:
        d = json.load(open(ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        d = {}
    d.setdefault('ligada', False)
    d.setdefault('itens', {})
    d.setdefault('carga', None)
    return d


def _salva(d):
    json.dump(d, open(ARQ + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(ARQ + '.tmp', ARQ)


def _catalogo():
    """Everything that can be injected, in the order it goes in."""
    c = []
    try:
        for p in poda._carrega()['perfis']:
            c.append({'id': 'poda:' + p['id'], 'grupo': 'Neural pruning', 'nome': p['nome'], 'det': f"{len(p['cortes'])} parts zeroed. {p['faz']}", 'um_so': 'poda'})
    except Exception:
        pass
    for rid, r in receitas.RECEITAS.items():
        c.append({'id': 'receita:' + rid, 'grupo': 'Recipes', 'nome': r['nome'], 'det': r['faz']})
    try:
        nt = sum(1 for t in troca._carrega()['trocas'] if t.get('ligada'))
        na = sum(1 for a in areas._carrega()['areas'] if a.get('ligada'))
    except Exception:
        nt = na = 0
    c.append({'id': 'trocas', 'grupo': 'Answer swap and Areas', 'nome': 'Swaps and areas that are switched on',
              'det': f'Now: {nt} swap(s) and {na} area(s) switched on in their own tabs.'})
    return c


def _um(iid):
    if iid.startswith('poda:'):
        poda._poe(iid[5:])
    elif iid.startswith('receita:'):
        receitas._poe(iid[8:], True)
    elif iid == 'trocas':
        troca._aplicar(troca._carrega())
        areas._aplica(areas._carrega())
    else:
        pv.fim('unknown item')


def _remapa():
    """New load: the map may have been built while the model was still loading. If nothing is edited, rebuild it."""
    with SRV.TRAVA:
        s = SRV.sessao()
        if s.est['editados']:
            return len(s.ende)
        try:
            os.remove(s.arq_estado)
        except OSError:
            pass
        SRV.SES['s'] = None
        return len(SRV.sessao().ende)


def _injetar(motivo, remapa):
    d = _carrega()
    cat = [c for c in _catalogo() if d['itens'].get(c['id'])]
    res, mapa = [], None
    if remapa:
        troca._passo('rebuilding the address map of the model', 2)
        mapa = _remapa()
    for i, c in enumerate(cat):
        troca._passo(f"injecting: {c['grupo']} · {c['nome']}", 5 + 90 * i / max(1, len(cat)))
        r = {'id': c['id'], 'nome': c['grupo'] + ' · ' + c['nome'], 'ok': True, 'erro': ''}
        try:
            _um(c['id'])
        except SystemExit as e:
            r.update(ok=False, erro=getattr(e, 'msg', None) or str(e) or 'error')
        except Exception as e:
            r.update(ok=False, erro=f'{type(e).__name__}: {e}')
        res.append(r)
    d = _carrega()
    d['ultima'] = {'quando': time.strftime('%d/%m %H:%M:%S'), 'motivo': motivo, 'itens': res, 'mapa': mapa}
    _salva(d)
    SRV._diario(evento='injection', motivo=motivo, itens=res, mapa=mapa)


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
    troca.JOB.update(rodando=True, erro='', pct=0, passo='starting')
    threading.Thread(target=roda, daemon=True).start()


def _pronto():
    try:
        return urllib.request.urlopen(SRV.MODELO_API + '/health', timeout=4).status == 200
    except Exception:
        return False


def _olha():
    try:
        pid, modelo, inicio = pv.achar_processo()
    except (SystemExit, OSError):
        VIVO.update(modelo='', estado='model offline')
        return
    chave = f'{pid}:{inicio}'
    VIVO.update(modelo=os.path.basename(modelo), chave=chave)
    d = _carrega()
    if d['carga'] == chave:
        VIVO['estado'] = 'model loaded'
        return
    if not _pronto():
        VIVO['estado'] = 'model loading'
        return
    if troca.JOB['rodando']:
        return
    primeira = d['carga'] is None
    d['carga'], d['carga_quando'] = chave, time.strftime('%d/%m %H:%M:%S')
    _salva(d)
    VIVO['estado'] = 'model loaded'
    if not primeira and d['ligada'] and any(d['itens'].values()):
        _job(lambda: _injetar('the model reloaded', True))


def _vigia():
    while True:
        time.sleep(5)
        try:
            _olha()
            VIVO['erro'] = ''
        except Exception as e:
            VIVO['erro'] = f'{type(e).__name__}: {e}'


def r_estado(_, q):
    d = _carrega()
    s = SRV.SES.get('s')
    ed = len(s.est['editados']) if s is not None else 0
    return {'ligada': d['ligada'], 'itens': [dict(c, marcado=bool(d['itens'].get(c['id']))) for c in _catalogo()], 'ultima': d.get('ultima'),
            'carga_quando': d.get('carga_quando'), 'vivo': VIVO, 'editados': ed, 'job': troca.JOB}


def r_config(_, q):
    d = _carrega()
    if 'ligada' in q:
        d['ligada'] = bool(q['ligada'])
    if q.get('item'):
        cat = {c['id']: c for c in _catalogo()}
        c = cat.get(q['item']) or pv.fim('unknown item')
        on = bool(q.get('marcado'))
        if on and c.get('um_so'):
            for o in cat.values():
                if o.get('um_so') == c['um_so']:
                    d['itens'][o['id']] = False
        d['itens'][c['id']] = on
    _salva(d)
    SRV._diario(evento='injection: settings', ligada=d['ligada'], itens=[k for k, v in d['itens'].items() if v])
    return {'ok': True}


def r_agora(_, q):
    if troca.JOB['rodando']:
        pv.fim('A job is already running; wait for it to finish.')
    if not any(_carrega()['itens'].values()):
        pv.fim('Nothing chosen to inject.')
    _job(lambda: _injetar('requested from the UI', False))
    return {'ok': True}


def rotas():
    return {'injecao_estado': r_estado, 'injecao_config': r_config, 'injecao_agora': r_agora}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.update({'injecao_config', 'injecao_agora'})
    threading.Thread(target=_vigia, daemon=True).start()
