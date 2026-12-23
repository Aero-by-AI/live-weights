"""Map of the states: each measured question becomes a point. The position comes from the states themselves (similar ones
stay close), the links are the most similar neighbours. Each swap, each mapping and each new question
adds points: the map gets more complete with use."""
import glob
import json
import os

import numpy as np

import pesos_vivo as pv
import troca

SRV = None
_CACHE = {}


def _pontos():
    d = troca._carrega()
    dono = {}
    for t in d['trocas']:
        for e in t['estados']:
            dono[e['id']] = t
    pts, H = [], []
    for a in sorted(glob.glob(os.path.join(troca.PASTA, 'estados', '*.npy'))):
        eid = os.path.basename(a)[:-4]
        try:
            info = json.load(open(a + '.json', encoding='utf-8'))
        except (OSError, ValueError):
            info = {}
        if info.get('pos', 0) != 0:
            continue
        t = dono.get(eid)
        p = info.get('pergunta', '')
        pts.append({'id': eid, 'pergunta': p, 'grupo': info.get('grupo', ''),
                    'resposta': (t or {}).get('original') or info.get('resposta') or d['base'].get(p) or info.get('ref_txt') or '',
                    'tipo': 'troca' if t else 'mapeado', 'troca': t and {'id': t['id'], 'nova': t['nova'], 'ligada': bool(t.get('ligada')), 'agora': t.get('agora', '')}})
        H.append(np.load(a))
    com_troca = {p['pergunta'] for p in pts if p['troca']}                 # the swapped question appears only once
    fica = [i for i, p in enumerate(pts) if p['troca'] or p['pergunta'] not in com_troca]
    pts, H = [pts[i] for i in fica], [H[i] for i in fica]
    return pts, (np.array(H) if H else np.zeros((0, 1)))


def r_estado(_, q):
    arqs = sorted(glob.glob(os.path.join(troca.PASTA, 'estados', '*.npy')))
    chave = (len(arqs), max([os.path.getmtime(a) for a in arqs] or [0]))
    pts, H = _pontos()
    if _CACHE.get('chave') != chave and len(pts) >= 3:
        X = H / np.linalg.norm(H, axis=1, keepdims=True)
        C = X @ X.T
        Xc = X - X.mean(0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        xy = Xc @ Vt[:2].T
        xy = xy / (np.abs(xy).max() or 1)
        viz = []
        for i in range(len(pts)):
            o = [j for j in np.argsort(-C[i]) if j != i][:4]
            viz.append([[int(j), round(float(C[i, j]), 3)] for j in o])
        _CACHE.update(chave=chave, xy=xy.round(4).tolist(), viz=viz, media=float((C.sum() - len(pts)) / max(1, len(pts) * (len(pts) - 1))))
    for i, p in enumerate(pts):
        if _CACHE.get('xy') and i < len(_CACHE['xy']):
            p['xy'], p['viz'] = _CACHE['xy'][i], _CACHE['viz'][i]
        else:
            p['xy'], p['viz'] = [0, 0], []
    return {'pontos': pts, 'job': troca.JOB, 'media': round(_CACHE.get('media', 0), 2)}


def _mapear(pergunta, grupo):
    troca._passo('reading the state of the question', 2)
    resp = troca._resp(pergunta)
    try:
        h, ref, ref_txt, erro = troca.medir(pergunta, 0, lambda f: troca._passo(troca.JOB['passo'], 2 + 96 * f), 'Mapa')
    finally:
        troca._restaura_tudo('Mapa')
    n = len(glob.glob(os.path.join(troca.PASTA, 'estados', 'b_*.npy')))
    eid = f'b_{n:03d}'
    while os.path.exists(troca._estado_arq(eid)):
        n += 1
        eid = f'b_{n:03d}'
    troca._guarda_estado(eid, h, {'pergunta': pergunta, 'pos': 0, 'ref': ref, 'ref_txt': ref_txt, 'resposta': resp, 'grupo': grupo, 'erro': erro})


def r_medir(_, q):
    pergunta = (q.get('pergunta') or '').strip()
    if not pergunta:
        pv.fim('Write the question.')
    for p in _pontos()[0]:
        if p['pergunta'] == pergunta:
            pv.fim('This question is already on the map.')
    return troca._job(lambda: _mapear(pergunta, (q.get('grupo') or '').strip()), 'reading one state', quem='Mapa')


def rotas():
    return {'mapa_estado': r_estado, 'mapa_medir': r_medir}


def ligar(srv):
    global SRV
    SRV = srv
    srv.SEM_TRAVA.update(rotas())
    srv.SO_DONO.add('mapa_medir')
