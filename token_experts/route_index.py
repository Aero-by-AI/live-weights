#!/usr/bin/env python3
"""Route index: links, in both directions, token <-> (layer, expert), using only what came from the model file.

Reads a moe_scanner scan folder (no weights, no engine) and writes a SQLite file that the debugger queries
at a stop. Each link states: read or write, method, score, how many deviations (z) and whether it passes the chance control
(the z of the most extreme token of 512 random directions, 95th percentile). Only links that pass enter the index, unless
--all is given. What the scan does not have yet (the input of the experts) appears as pending, not as empty.

  route_index.py build PASTA_DA_VARREDURA [--out ARQ.sqlite] [--all]
  route_index.py status ARQ
  route_index.py token  ARQ TEXTO_OU_ID        who writes and who reads this token, and at which layers it is worth stopping
  route_index.py expert ARQ CAMADA ESP         what this expert writes and reads (-1 = the shared expert)
  route_index.py stop   ARQ CAMADA E1,E2,...   [--weights p1,p2,...] [--in ID] [--watch ID1,ID2]
                                               at a stop: what each active expert usually writes, whether the input
                                               token is in their read lexicon, and who pushes the candidates
All queries accept --json.
"""
import argparse
import json
import os
import sqlite3
import sys
import time

import numpy as np

VERSION = 1
SHARED = -1                      # number of the shared expert
# id: (name, direction, table, what was projected)
METHODS = {
    1: ('write_out', 'write', 'out', 'direcoes de escrita do especialista na tabela de saida'),
    2: ('key_in', 'read', 'in', 'chave do roteador na tabela de entrada'),
    3: ('key_out', 'read', 'out', 'chave do roteador na tabela de saida'),
    4: ('gate_in', 'read', 'in', 'direcoes de leitura da porta na tabela de entrada'),
    5: ('gate_out', 'read', 'out', 'direcoes de leitura da porta na tabela de saida'),
}
# One measurement per group: norm = deviation, stable rank = 1/energia1, row peak = column peak = range,
# and the simulated quantization is a function of the tail (testes/limites/ligacao-correlacionar-medidas.md).
EXPERT_COLS = ('key_neighbor', 'key_cos', 'key_close', 'write_twin', 'write_twin_cos', 'stable_rank', 'effective_rank',
               'norm', 'kurtosis', 'row_peak', 'lex_z', 'key_gain', 'key_gain_others', 'gates_open', 'gates_open_others')


def _npz(pasta, nome, L=None):
    p = os.path.join(pasta, nome + ('_%02d' % L if L is not None else '') + '.npz')
    return np.load(p) if os.path.exists(p) else None


def _links(z, pre, meio, dirs):
    """Rows (expert, direction, pole, place, token, score, z) of a lexical signature block.
    dirs: list of (index in the file, number of the direction to write)."""
    pos, vpos, neg, vneg = (z[pre + meio + q] for q in ('pos', 'vpos', 'neg', 'vneg'))
    med, dsv = z[pre + meio + 'media'].astype(np.float64), np.maximum(z[pre + meio + 'desvio'].astype(np.float64), 1e-30)
    c, _, n = pos.shape
    esp = np.full(c, SHARED) if pre else np.arange(c)
    out = []
    for i, d in dirs:
        for polo, tok, val, zz in ((1, pos[:, i], vpos[:, i], (vpos[:, i] - med[:, i, None]) / dsv[:, i, None]),
                                   (-1, neg[:, i], vneg[:, i], (med[:, i, None] - vneg[:, i]) / dsv[:, i, None])):
            out.append(np.stack([np.repeat(esp, n), np.full(c * n, d), np.full(c * n, polo), np.tile(np.arange(n), c),
                                 tok.reshape(-1), val.reshape(-1).astype(np.float64), zz.reshape(-1)], 1))
    return np.concatenate(out) if out else np.empty((0, 7))


def read_scan(pasta):
    """Everything the index uses, taken from the scan folder: {method: {layer: rows}}, measurements and controls."""
    ind = json.load(open(os.path.join(pasta, 'indice.json'), encoding='utf-8'))
    camadas = [int(L) for L in ind['camadas']]
    ctl = {}
    z = _npz(pasta, 'lexico_controle')
    if z is not None:
        ctl[1] = z['z']
    z = _npz(pasta, 'lexent_controle')
    if z is not None:
        for m in (2, 4):
            if 'e' in z.files:
                ctl[m] = z['e']
        for m in (3, 5):
            if 'o' in z.files:
                ctl[m] = z['o']
    links = {m: {} for m in METHODS}
    for L in camadas:
        z = _npz(pasta, 'lexico', L)
        if z is not None:
            k = z['pos'].shape[1]
            partes = [_links(z, '', '', [(i, i) for i in range(k)])]
            if 'c_pos' in z.files:
                partes.append(_links(z, 'c_', '', [(i, i) for i in range(z['c_pos'].shape[1])]))
            links[1][L] = np.concatenate(partes)
        z = _npz(pasta, 'lexent', L)
        if z is None:
            continue
        for tab, mk, mg in (('e_', 2, 4), ('o_', 3, 5)):
            for pre in ('', 'c_'):
                if pre + tab + 'pos' not in z.files:
                    continue
                k, tem = z[pre + tab + 'pos'].shape[1], bool(int(z[pre + 'tem_chave']))
                if tem:
                    links[mk].setdefault(L, []).append(_links(z, pre, tab, [(0, 0)]))
                links[mg].setdefault(L, []).append(_links(z, pre, tab, [(i, i - tem) for i in range(int(tem), k)]))
        for m in (2, 3, 4, 5):
            if isinstance(links[m].get(L), list):
                links[m][L] = np.concatenate(links[m][L])
    rot, rel = _npz(pasta, 'roteador'), _npz(pasta, 'relacoes')
    onde = {int(L): i for i, L in enumerate(rot['camadas'])} if rot is not None else {}
    onde_rel = {int(L): i for i, L in enumerate(rel['camadas'])} if rel is not None else {}
    medidas = {}
    for L in camadas:
        e, f, lx, en = (_npz(pasta, q, L) for q in ('escrita', 'forma', 'lexico', 'entrada'))
        if e is None:
            continue
        c = len(e['norma'])
        col = {q: [None] * c for q in EXPERT_COLS}

        def poe(nome, v):
            col[nome] = [float(x) if np.isfinite(x) else None for x in np.asarray(v, dtype=np.float64)]
        poe('stable_rank', e['estavel']); poe('effective_rank', e['efetivo']); poe('norm', e['norma'])
        if f is not None:
            poe('kurtosis', f['curtose']); poe('row_peak', f['pico_linha'])
        if lx is not None:
            poe('lex_z', lx['ztopo'][:, 0])
        if L in onde and rot['viz'].shape[1] == c:
            i = onde[L]
            col['key_neighbor'] = [int(x) for x in rot['viz'][i]]
            poe('key_cos', rot['cos'][i]); poe('key_close', rot['n05'][i])
        if L in onde_rel and rel['escrita_viz'].shape[1] == c:
            i = onde_rel[L]
            col['write_twin'] = [int(x) for x in rel['escrita_viz'][i]]
            poe('write_twin_cos', rel['escrita_max'][i])
        if en is not None and 'chave_porta' in en.files:
            poe('key_gain', en['chave_porta']); poe('key_gain_others', en['chave_porta_outras'])
            poe('gates_open', en['abre']); poe('gates_open_others', en['abre_outras'])
        medidas[L] = col
    tok = os.path.join(pasta, 'tokens.json')
    return {'indice': ind, 'camadas': camadas, 'links': links, 'controle': ctl, 'medidas': medidas,
            'tokens': json.load(open(tok, encoding='utf-8')) if os.path.exists(tok) else None}


def build(pasta, out=None, tudo=False):
    t0 = time.time()
    s = read_scan(pasta)
    out = out or os.path.join(pasta, 'route_index.sqlite')
    if os.path.exists(out):
        os.remove(out)
    db = sqlite3.connect(out)
    db.executescript("""
        create table meta(key text primary key, value text);
        create table methods(id integer primary key, name text, sense text, tbl text, what text, status text,
                             chance_p95 real, chance_median real, links_scanned integer, links_kept integer);
        create table tokens(id integer primary key, piece text);
        create table experts(layer integer, expert integer, %s, primary key(layer, expert));
        create table links(token integer, layer integer, expert integer, method integer, dir integer, pole integer,
                           rank integer, score real, z real, above integer);
    """ % ', '.join(q + (' integer' if q in ('key_neighbor', 'write_twin') else ' real') for q in EXPERT_COLS))
    resumo = {}
    for m, (nome, sentido, tab, oque) in METHODS.items():
        por_camada = s['links'][m]
        corte = float(np.percentile(s['controle'][m], 95)) if m in s['controle'] else None
        med = float(np.median(s['controle'][m])) if m in s['controle'] else None
        lidas = guardadas = 0
        for L, a in por_camada.items():
            passa = a[:, 6] > corte if corte is not None else np.zeros(len(a), bool)
            lidas += len(a)
            b = a if (tudo or corte is None) else a[passa]
            pb = passa if (tudo or corte is None) else passa[passa]
            guardadas += len(b)
            db.executemany('insert into links values(?,?,?,?,?,?,?,?,?,?)',
                           [(int(r[4]), L, int(r[0]), m, int(r[1]), int(r[2]), int(r[3]), float(r[5]), float(r[6]),
                             (int(p) if corte is not None else None)) for r, p in zip(b, pb)])
        estado = 'pronto' if por_camada else 'pendente'
        if por_camada and corte is None:
            estado = 'sem controle'
        db.execute('insert into methods values(?,?,?,?,?,?,?,?,?,?)', (m, nome, sentido, tab, oque, estado, corte, med, lidas, guardadas))
        resumo[nome] = {'estado': estado, 'lidas': lidas, 'guardadas': guardadas, 'corte_z': corte}
    for L, col in s['medidas'].items():
        c = len(col['norm'])
        db.executemany('insert into experts values(%s)' % ','.join('?' * (2 + len(EXPERT_COLS))),
                       [(L, e) + tuple(col[q][e] for q in EXPERT_COLS) for e in range(c)])
    if s['tokens']:
        db.executemany('insert into tokens values(?,?)', list(enumerate(s['tokens'])))
    db.executescript("""
        create index links_token on links(token, method);
        create index links_expert on links(layer, expert, method);
        create index tokens_piece on tokens(piece);
    """)
    ind = s['indice']
    sem = [n for n, x in resumo.items() if x['estado'] == 'sem controle']
    com = [n for n, x in resumo.items() if x['estado'] == 'pronto']
    guarda = 'all' if tudo else 'above chance' if not sem else \
        ('above chance: %s; all, no control: %s' % (', '.join(com), ', '.join(sem)) if com else 'all, no control')
    meta = {'version': VERSION, 'model': ind.get('modelo', {}).get('general.name'), 'scan_identity': ind.get('identidade'),
            'scan_when': ind.get('quando'), 'scan_files': ind.get('arquivos'), 'layers': s['camadas'],
            'experts_per_layer': max((len(c['norm']) for c in s['medidas'].values()), default=0),
            'tokens': len(s['tokens'] or []), 'kept': guarda, 'no_control': sem, 'built': time.strftime('%d/%m/%Y %H:%M'),
            'pending': [METHODS[m][0] for m in METHODS if not s['links'][m]]}
    db.executemany('insert into meta values(?,?)', [(k, json.dumps(v, ensure_ascii=False)) for k, v in meta.items()])
    db.commit()
    db.close()
    return {'arquivo': out, 'mb': round(os.path.getsize(out) / 1e6, 1), 'segundos': round(time.time() - t0, 1), 'metodos': resumo, 'meta': meta}


# ---------------------------------------------------------------- consultas

def abrir(arq):
    db = sqlite3.connect('file:%s?mode=ro' % arq.replace('\\', '/'), uri=True)
    db.row_factory = sqlite3.Row
    return db


def meta(db):
    return {r['key']: json.loads(r['value']) for r in db.execute('select * from meta')}


def metodos(db):
    return {r['id']: dict(r) for r in db.execute('select * from methods')}


def piece(db, i):
    r = db.execute('select piece from tokens where id=?', (i,)).fetchone()
    return r['piece'] if r else None


def resolve(db, texto):
    """Text or number -> list of IDs. Text matches the exact token and the variants with a leading space; a number that is not a token is an ID."""
    t = str(texto)
    alvo = {t, ' ' + t, '\u0120' + t, '\u2581' + t}
    ids = [r['id'] for r in db.execute('select id from tokens where piece in (%s)' % ','.join('?' * len(alvo)), tuple(alvo))]
    return ids or ([int(t)] if t.lstrip('-').isdigit() else [])


def _linha(db, r, M):
    return {'token': r['token'], 'piece': piece(db, r['token']), 'layer': r['layer'], 'expert': r['expert'],
            'method': M[r['method']]['name'], 'sense': M[r['method']]['sense'], 'dir': r['dir'], 'pole': r['pole'],
            'rank': r['rank'], 'score': r['score'], 'z': round(r['z'], 2), 'above_chance': r['above']}


def _cachos(db, layer, esps):
    """Pairs of experts in the list that are key neighbors: they count as one piece of evidence, not two."""
    viz = {r['expert']: r['key_neighbor'] for r in db.execute(
        'select expert, key_neighbor from experts where layer=? and expert in (%s)' % ','.join('?' * len(esps)), (layer, *esps))}
    return sorted({tuple(sorted((a, b))) for a, b in viz.items() if b in viz and a != b})


def q_token(db, texto, limite=40):
    M, ids = metodos(db), resolve(db, texto)
    r = {'ids': [{'id': i, 'piece': piece(db, i)} for i in ids], 'pending': meta(db)['pending'], 'write': [], 'read': [], 'where': []}
    if not ids:
        return r
    marca = ','.join('?' * len(ids))
    for sentido in ('write', 'read'):
        ms = [m for m in M if M[m]['sense'] == sentido]
        rows = db.execute('select * from links where token in (%s) and method in (%s) order by z desc limit ?'
                          % (marca, ','.join(map(str, ms))), (*ids, limite)).fetchall()
        r[sentido] = [_linha(db, x, M) for x in rows]
    for x in db.execute('select layer, count(distinct expert) n, max(z) z from links where token in (%s) and method=1 '
                        'group by layer order by z desc' % marca, ids):
        esps = [y['expert'] for y in db.execute('select distinct expert from links where token in (%s) and method=1 and layer=?' % marca,
                                                (*ids, x['layer']))]
        r['where'].append({'layer': x['layer'], 'experts': x['n'], 'best_z': round(x['z'], 2), 'same_cluster': _cachos(db, x['layer'], esps)})
    return r


def q_expert(db, layer, esp, por_metodo=12):
    M = metodos(db)
    e = db.execute('select * from experts where layer=? and expert=?', (layer, esp)).fetchone()
    r = {'layer': layer, 'expert': esp, 'measures': dict(e) if e else None, 'pending': meta(db)['pending'], 'links': {}}
    for m in M:
        rows = db.execute('select * from links where layer=? and expert=? and method=? order by z desc limit ?',
                          (layer, esp, m, por_metodo)).fetchall()
        if rows or M[m]['status'] != 'pendente':
            r['links'][M[m]['name']] = [_linha(db, x, M) for x in rows]
    return r


def q_stop(db, layer, esps, pesos=None, token_in=None, watch=(), por_esp=6):
    """At a stop in layer `layer` with the experts `esps` chosen by the router (and the weights, if any)."""
    M = metodos(db)
    esps = list(esps)
    pesos = list(pesos) if pesos else [None] * len(esps)
    if len(pesos) != len(esps):
        raise ValueError('%d especialistas e %d pesos: tem de ser um peso por especialista' % (len(esps), len(pesos)))
    r = {'layer': layer, 'pending': meta(db)['pending'], 'active': [], 'same_cluster': _cachos(db, layer, list(esps)),
         'token_in': None, 'watch': []}
    for e, p in sorted(zip(esps, pesos), key=lambda x: -(x[1] or 0)):
        rows = db.execute('select * from links where layer=? and expert=? and method=1 order by z desc limit ?', (layer, e, por_esp)).fetchall()
        mz = db.execute('select key_neighbor, key_cos, lex_z, key_gain, gates_open from experts where layer=? and expert=?', (layer, e)).fetchone()
        r['active'].append({'expert': e, 'weight': p, 'measures': dict(mz) if mz else None,
                            'writes': [{'piece': piece(db, x['token']), 'token': x['token'], 'pole': x['pole'], 'dir': x['dir'], 'z': round(x['z'], 2)} for x in rows]})
    marca = ','.join('?' * len(esps))
    if token_in is not None:
        ids = resolve(db, token_in)
        lidos = db.execute('select * from links where layer=? and expert in (%s) and token in (%s) and method in (2,3,4,5) order by z desc'
                           % (marca, ','.join('?' * len(ids))), (layer, *esps, *ids)).fetchall() if ids else []
        r['token_in'] = {'ids': ids, 'read_by_active': [_linha(db, x, M) for x in lidos],
                         'status': 'pendente' if all(M[m]['status'] == 'pendente' for m in (2, 3, 4, 5)) else 'pronto'}
    for w in watch:
        ids = resolve(db, w)
        if not ids:
            r['watch'].append({'token': w, 'ids': []})
            continue
        mi = ','.join('?' * len(ids))
        rows = db.execute('select * from links where layer=? and token in (%s) and method=1 order by z desc' % mi, (layer, *ids)).fetchall()
        r['watch'].append({'token': w, 'ids': ids,
                           'active': [_linha(db, x, M) for x in rows if x['expert'] in esps],
                           'not_active': [_linha(db, x, M) for x in rows if x['expert'] not in esps][:8],
                           'other_layers': [dict(x) for x in db.execute(
                               'select layer, count(distinct expert) experts, round(max(z),2) best_z from links where token in (%s) and method=1 '
                               'and layer<>? group by layer order by best_z desc limit 6' % mi, (*ids, layer))]})
    return r


def q_status(db):
    return {'meta': meta(db), 'methods': list(metodos(db).values()),
            'links': db.execute('select count(*) from links').fetchone()[0],
            'experts': db.execute('select count(*) from experts').fetchone()[0],
            'tokens_linked': db.execute('select count(distinct token) from links').fetchone()[0]}


# ---------------------------------------------------------------- texto

def _p(s):
    return repr(s) if s is not None else '?'


def _mostra(nome, r):
    o = []
    if nome == 'status':
        m = r['meta']
        o.append('%s: %d camadas, %d especialistas por camada, %d tokens; indice de %s; guarda: %s'
                 % (m['model'], len(m['layers']), m['experts_per_layer'], m['tokens'], m['built'], m['kept']))
        o.append('%d ligacoes, %d especialistas, %d tokens com alguma ligacao' % (r['links'], r['experts'], r['tokens_linked']))
        for x in r['methods']:
            if x['status'] == 'pendente':
                o.append('  %-10s %-6s PENDENTE (a varredura ainda nao tem: %s)' % (x['name'], x['sense'], x['what']))
            elif x['status'] == 'sem controle':
                o.append('  %-10s %-6s SEM CONTROLE: %d de %d ligacoes guardadas, nenhuma comparada com o acaso'
                         % (x['name'], x['sense'], x['links_kept'], x['links_scanned']))
            else:
                o.append('  %-10s %-6s %s: %d de %d ligacoes acima do acaso (corte z %.2f; mediana do acaso %.2f)'
                         % (x['name'], x['sense'], x['status'], x['links_kept'], x['links_scanned'], x['chance_p95'] or 0, x['chance_median'] or 0))
    elif nome == 'token':
        o.append('token: ' + (', '.join('%d %s' % (x['id'], _p(x['piece'])) for x in r['ids']) or 'nao achei'))
        o.append('onde parar (camadas em que algum especialista escreve este token acima do acaso):')
        for x in r['where'][:12]:
            o.append('  camada %2d: %d especialistas, melhor z %.2f%s' % (x['layer'], x['experts'], x['best_z'],
                     ('; mesmo cacho de chave: %s' % x['same_cluster']) if x['same_cluster'] else ''))
        for s, t in (('write', 'quem escreve'), ('read', 'quem le')):
            o.append(t + ':' + ('' if r[s] else (' PENDENTE' if s == 'read' and r['pending'] else ' nada acima do acaso')))
            for x in r[s][:16]:
                o.append('  camada %2d esp %3d  %-9s dir %d polo %+d  z %.2f  %s' % (x['layer'], x['expert'], x['method'], x['dir'], x['pole'], x['z'], _p(x['piece'])))
    elif nome == 'expert':
        o.append('camada %d, especialista %d: %s' % (r['layer'], r['expert'], json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                 for k, v in (r['measures'] or {}).items() if k not in ('layer', 'expert') and v is not None}, ensure_ascii=False)))
        for m, ls in r['links'].items():
            o.append('  %s: %s' % (m, ', '.join('%s%s z%.1f' % ('+' if x['pole'] > 0 else '-', _p(x['piece']), x['z']) for x in ls) or 'nada acima do acaso'))
        if r['pending']:
            o.append('  pendente: ' + ', '.join(r['pending']))
    elif nome == 'stop':
        o.append('parada na camada %d' % r['layer'] + (('; vizinhos de chave entre os ativos: %s' % r['same_cluster']) if r['same_cluster'] else ''))
        for a in r['active']:
            o.append('  esp %3d%s  escreve: %s' % (a['expert'], (' peso %.3f' % a['weight']) if a['weight'] is not None else '',
                     ', '.join('%s%s z%.1f' % ('+' if x['pole'] > 0 else '-', _p(x['piece']), x['z']) for x in a['writes']) or 'nada acima do acaso'))
        if r['token_in']:
            t = r['token_in']
            o.append('  token de entrada %s: %s' % (t['ids'], 'PENDENTE (falta a entrada na varredura)' if t['status'] == 'pendente' else
                     (', '.join('esp %d %s z%.1f' % (x['expert'], x['method'], x['z']) for x in t['read_by_active']) or 'nenhum ativo o le acima do acaso')))
        for w in r['watch']:
            o.append('  candidato %s %s: ativos que o escrevem: %s; outros da camada: %s; outras camadas: %s' % (
                w['token'], w['ids'],
                ', '.join('esp %d polo %+d z%.1f' % (x['expert'], x['pole'], x['z']) for x in w.get('active', [])) or 'nenhum',
                ', '.join('esp %d z%.1f' % (x['expert'], x['z']) for x in w.get('not_active', [])) or 'nenhum',
                ', '.join('camada %d (%d esp, z%.1f)' % (x['layer'], x['experts'], x['best_z']) for x in w.get('other_layers', [])) or 'nenhuma'))
    return '\n'.join(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build'); b.add_argument('pasta'); b.add_argument('--out'); b.add_argument('--all', action='store_true')
    for nome in ('status', 'token', 'expert', 'stop'):
        q = sp.add_parser(nome); q.add_argument('arq'); q.add_argument('--json', action='store_true')
        if nome == 'token':
            q.add_argument('texto')
        if nome in ('expert', 'stop'):
            q.add_argument('camada', type=int)
        if nome == 'expert':
            q.add_argument('esp', type=int)
        if nome == 'stop':
            q.add_argument('esps'); q.add_argument('--weights'); q.add_argument('--in', dest='entra'); q.add_argument('--watch', default='')
    a = ap.parse_args(argv)
    if a.cmd == 'build':
        r = build(a.pasta, a.out, a.all)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0
    db = abrir(a.arq)
    if a.cmd == 'status':
        r = q_status(db)
    elif a.cmd == 'token':
        r = q_token(db, a.texto)
    elif a.cmd == 'expert':
        r = q_expert(db, a.camada, a.esp)
    else:
        try:
            r = q_stop(db, a.camada, [int(x) for x in a.esps.split(',')], [float(x) for x in a.weights.split(',')] if a.weights else None,
                       a.entra, [x for x in a.watch.split(',') if x])
        except ValueError as e:
            print(e)
            return 1
    txt = json.dumps(r, ensure_ascii=False, indent=1) if a.json else _mostra(a.cmd, r)
    sys.stdout.buffer.write((txt + '\n').encode('utf-8'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
