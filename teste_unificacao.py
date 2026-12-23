"""Tests of the unification (single reservation, ownership of parts, single grader). No model, no GPU, no network:
the GGUF is a small file, the memory is a bytearray, and the "model" is softmax(output.weight . h)."""
import glob
import json
import math
import os
import random
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import unittest
import zlib
from unittest.mock import patch

import numpy as np

import pesos_vivo as pv
import pesos_servidor as srv
import correcao
import posse
import trabalho
import areas, caminho, conhecer, entorno, gaiola, injecao, juiz, mapa, medida, nomes, poda, prova, receitas, regras, triagem, troca

T = troca.T
VOC, DIM = 99, 8
SONDAS = [(i, f't{i:02d}') for i in range(VOC - 17, VOC)]
PODADA = 'blk.44.ffn_down_shexp.weight'
CORTES = [PODADA, 'blk.3.attn_output.weight']


class Memoria:
    ao_gravar, proibido = None, ()

    def __init__(self, dados):
        self.b = bytearray(dados)

    def ler(self, end, n):
        return bytes(self.b[end:end + n])

    def gravar(self, end, dados):
        if self.ao_gravar:
            self.ao_gravar(end, len(dados))
        self.b[end:end + len(dados)] = dados


class Sessao(pv.Sessao):
    def __init__(self, pasta, voc=None, tipo='F32', dim=None):
        voc, dim = voc or VOC, dim or DIM
        rng, formas_t = np.random.default_rng(3), {T: [dim, voc], 'blk.44.ffn_down_shexp.weight': [16, 12], 'blk.45.ffn_down_shexp.weight': [16, 12],
                                                   'blk.3.attn_output.weight': [8, 12], 'blk.0.ssm_out.weight': [8, 12], 'blk.0.ffn_down_exps.weight': [4, 3, 8]}
        arq, pos, self.tensores, self.ende, partes = os.path.join(pasta, 'falso.gguf'), 0, {}, {}, []
        for nome, d in formas_t.items():
            n = int(np.prod(d))
            x = rng.standard_normal(n).astype('<f4')
            if nome == T and tipo == 'F32':
                x[(voc - 17) * dim:] *= .05                                          # probes: words that never reach the 20 most likely
            q, b = tipo if nome == T else 'F32', x.tobytes()
            if q == 'Q8_0':                                                           # real bytes of the format: scale f2 + 32 int8
                bl = np.zeros(n // 32, pv.Q8)
                bl['d'], bl['q'] = .01, rng.integers(-127, 128, (n // 32, 32))
                b = bl.tobytes()
            elif q != 'F32':                                                        # the others: only the bytes matter for ownership
                e, tam = pv.LEITURA[q]
                b = rng.integers(0, 256, -(-n // e) * tam, np.uint8).tobytes()
            partes.append(b)
            self.tensores[nome] = {'dims': d, 'tipo': q, 'arq': arq, 'pos': pos, 'bytes': len(b), 'n': n}
            self.ende[nome] = pos
            pos += len(b)
        with open(arq, 'wb') as f:
            f.write(b''.join(partes))
        self.disco = b''.join(partes)
        self.pid, self.inicio, self.modelo, self.motor, self.porta = 1, '1', arq, 'gufo', 8091
        self.mem, self.arq_estado = Memoria(self.disco), os.path.join(pasta, 'estado.json')
        self.est = {'inicio': '1', 'modelo': arq, 'editados': {}, 'ende': self.ende}

    def linha(self, i, nome=T):
        return pv.ler_faixa(self, nome, i * self.tensores[nome]['dims'][0], self.tensores[nome]['dims'][0])

    def igual(self, nome=None):
        """Is memory equal to disk (the tensor, or everything)?"""
        return pv.difere(self, nome) == 0 if nome else bytes(self.mem.b) == self.disco


def _h(texto, pos):
    return np.random.default_rng(zlib.crc32(f'{texto}|{pos}'.encode())).standard_normal(DIM) * 1.5


class Base(unittest.TestCase):
    def usa(self, **k):
        """Another fake session (larger vocabulary, quantized tensor)."""
        self.s = srv.SES['s'] = Sessao(self.pasta, **k)
        self.s.mem.ao_gravar = srv._gancho
        return self.s

    def setUp(self):
        self.pasta = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        s = self.usa()
        trabalho.DONO = None
        srv.HIST.clear()
        ps = [patch.object(srv, 'sessao', lambda: self.s), patch.object(srv, 'DIARIO', self.pasta + '/diario.jsonl'), patch.object(srv, 'ENSAIO_ARQ', self.pasta + '/ensaio.json'),
              patch.object(srv, 'CONCEITOS', self.pasta + '/conceitos'), patch.object(medida, 'pedir', self.pedir), patch.object(srv, '_pedir', self.pedir_curto),
              patch.object(troca, '_tok', lambda x: [int(i) for i in re.findall(r't(\d\d)', x)]), patch.object(pv, 'fim', self.fim)]
        for m in (troca, areas, poda, receitas, prova, triagem, injecao, nomes, entorno):
            p = os.path.join(self.pasta, m.__name__)
            os.makedirs(p)
            ps.append(patch.object(m, 'PASTA', p))
            if hasattr(m, 'ARQ'):
                ps.append(patch.object(m, 'ARQ', os.path.join(p, os.path.basename(m.ARQ))))
        for m in (troca, areas, poda, receitas, prova, triagem, injecao, nomes, entorno, conhecer, caminho, juiz, mapa, medida, gaiola):
            ps.append(patch.object(m, 'SRV', srv))
        for p in ps:
            p.start()
            self.addCleanup(p.stop)
        self.poe(poda.ARQ, {'total': 9, 'medido': '', 'perfis': [{'id': 'leve', 'nome': 'Light pruning', 'faz': '', 'cortes': CORTES, 'novas': [], 'gerais': []}]})
        self.poe(troca.PASTA + '/sondas.json', SONDAS)
        troca.JOB.update(rodando=False, passo='', pct=0, erro='', fim='')

    def tearDown(self):
        self.espera()

    @staticmethod
    def fim(msg):
        e = SystemExit(1)
        e.msg = msg
        raise e

    @staticmethod
    def poe(arq, dado):
        os.makedirs(os.path.dirname(arq), exist_ok=True)
        with open(arq, 'w', encoding='utf-8') as f:
            json.dump(dado, f)

    @staticmethod
    def le(arq):
        with open(arq, encoding='utf-8') as f:
            return json.load(f)

    def pedir(self, texto, n):
        W, toks = np.array([self.s.linha(i) for i in range(VOC)], np.float64), []
        for p in range(n):
            z = W @ _h(texto, p)
            lp = z - np.log(np.exp(z - z.max()).sum()) - z.max()
            o = np.argsort(-lp, kind='stable')[:20]
            toks.append((f't{o[0]:02d}', float(lp[o[0]]), [(f't{i:02d}', float(lp[i])) for i in o]))
        return ''.join(t[0] for t in toks), toks

    def pedir_curto(self, texto, n):
        return {'choices': [{'message': {'content': self.pedir(texto, 2)[0]}}]}

    def espera(self):
        for _ in range(3000):
            if trabalho.DONO is None:
                return
            time.sleep(0.01)
        self.fail('the reservation got stuck: ' + trabalho.ocupado())

    def recusa(self, fn, *trechos):
        with self.assertRaises(SystemExit) as c:
            fn()
        for t in trechos:
            self.assertIn(t, c.exception.msg)
        return c.exception.msg

    def segura(self, rota, q, alvo, nome):
        """Starts the real job through the route, with its core (alvo.nome) held until the returned event is set."""
        segue, entrou = threading.Event(), threading.Event()

        def miolo(*a, **k):
            entrou.set()
            segue.wait(20)
        p = patch.object(alvo, nome, miolo)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(segue.set)
        rota(None, q)
        self.assertTrue(entrou.wait(10))
        return segue


class Passo1(Base):
    def test_filas_diferentes_nao_rodam_juntas(self):
        casos = [('Nomes (measuring with the rules)', nomes.r_regras, {}, nomes, '_rodar_regras'),
                 ('Mapa (reading one state)', mapa.r_medir, {'pergunta': 'p'}, mapa, '_mapear'),
                 ('Triagem (scan)', triagem.r_varrer, {}, triagem, '_varrer'),
                 ('Poda (turning pruning on or off)', poda.r_ligar, {'id': 'leve', 'ligada': 1}, poda, '_poe')]
        outros = [lambda: conhecer.a_perfil(None, {'dominio': 'datas'}), lambda: conhecer.a_sinal(None, {'pergunta': 'x'}),
                  lambda: caminho.a_pular(None, {'camadas': [0], 'n': 2}), lambda: entorno.a_iniciar(None, {'tarefa': 'medir'}),
                  lambda: receitas.r_ligar(None, {'id': 'calma', 'ligada': 1}), lambda: areas.r_ligar(None, {'id': 'x', 'ligada': 1}),
                  lambda: troca.r_perguntar(None, {'texto': 'oi'}), lambda: juiz.a_controles(None, {}), lambda: triagem.r_varrer(None, {}),
                  lambda: poda.r_ligar(None, {}), lambda: nomes.r_rodar(None, {}), lambda: troca.r_criar(None, {'pergunta': 'a', 'nova': 'b'})]
        for quem, rota, q, alvo, fn in casos:
            segue = self.segura(rota, q, alvo, fn)
            hora = trabalho.DONO['hora']
            for o in outros:
                self.assertEqual(self.recusa(o), f'The weights are in use by {quem} since {hora}.')
            self.assertTrue(troca.JOB['rodando'])
            segue.set()
            self.espera()
            self.assertFalse(troca.JOB['rodando'])
            patch.stopall()
            self.doCleanups()
            self.setUp()
        self.assertTrue(self.s.igual())

    def test_entorno_e_conhecer_seguram_os_outros(self):
        segue = threading.Event()
        with patch.dict(entorno.TAREFAS, medir=lambda q: segue.wait(20)):
            entorno.a_iniciar(None, {'tarefa': 'medir'})
            self.recusa(lambda: troca.r_criar(None, {'pergunta': 'a', 'nova': 't05'}), 'Entorno (medir)')
            self.recusa(lambda: srv.executa('por', {'t': T, 'linha': 1, 'coluna': 1, 'valor': 1}), 'Entorno (medir)')
            self.assertEqual({k: entorno.JOB.get(k) for k in ('nome', 'rodando', 'feito', 'total')}, dict(nome='medir', rodando=True, feito=0, total=0))
            segue.set()
            self.espera()
        self.assertFalse(entorno.JOB['rodando'])
        self.assertTrue(entorno.JOB['resultado'])
        conhecer._reserva('capability profile')
        self.recusa(lambda: entorno.a_iniciar(None, {'tarefa': 'medir'}), 'Conhecer (capability profile)')
        conhecer.OCUPADO.release()
        self.assertEqual(trabalho.ocupado(), '')

    def test_solta_depois_de_erro(self):
        def quebra(*a):
            raise ValueError('broke')
        for alvo, fn, rota, q in [(troca, '_criar', troca.r_criar, {'pergunta': 'a', 'nova': 't05'}), (poda, '_poe', poda.r_ligar, {}),
                                  (triagem, '_varrer', triagem.r_varrer, {}), (nomes, '_rodar_regras', nomes.r_regras, {})]:
            with patch.object(alvo, fn, quebra):
                rota(None, q)
                self.espera()
            self.assertEqual((troca.JOB['rodando'], troca.JOB['erro']), (False, 'ValueError: broke'))
        with patch.object(entorno, '_perguntar', quebra):
            with self.assertRaises(ValueError):
                conhecer.a_perfil(None, {'dominio': 'datas'})
        self.assertEqual(trabalho.ocupado(), '')
        with patch.object(troca, '_reaplicar', quebra), patch.object(troca, '_aplicar', quebra):          # the final reapply fails too
            troca.r_ligar(None, {'id': 'todas', 'ligada': 0})
            self.espera()
        self.assertEqual(troca.JOB['erro'], 'ValueError: broke | while reapplying: broke')
        with patch.dict(entorno.TAREFAS, medir=quebra):
            entorno.a_iniciar(None, {'tarefa': 'medir'})
            self.espera()
        self.assertEqual((entorno.JOB['rodando'], entorno.JOB['erro']), (False, 'ValueError: broke'))

    def test_exige_original_devolve_a_reserva(self):
        self.s.marcar('blk.0.ssm_out.weight', 'manual')
        self.recusa(lambda: conhecer.a_desligar(None, {'alvos': [[0, 1]], 'perguntas': ['x'], 'semente': 1}), 'not equal to the champion')
        self.recusa(lambda: caminho.a_pular(None, {'camadas': [0], 'n': 2}), 'not equal to the champion')
        self.assertEqual(trabalho.ocupado(), '')
        self.assertIn('blk.0.ssm_out.weight', self.s.est['editados'])              # the owner's edit stays as it was

    def test_editor_recusa_durante_trabalho_e_volta(self):
        por = {'t': 'blk.0.ssm_out.weight', 'linha': 1, 'coluna': 1, 'valor': 5}
        srv.executa('por', por)
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        antes = bytes(self.s.mem.b)
        segue = self.segura(nomes.r_regras, {}, nomes, '_rodar_regras')
        for nome in sorted(srv.ESCREVE):
            q = dict(por, t='tudo') if nome == 'restaurar' else dict(por, itens=[{'linha': 0, 'vetor': [0] * 8}], nome='x', arquivo='x', forca=0)
            self.recusa(lambda: srv.executa(nome, q), 'in use by Nomes (measuring with the rules) since ')
        self.recusa(lambda: srv.executa('conceito_forca', {'nome': 'c', 'forca': 0}), 'in use by Nomes')
        self.assertEqual(bytes(self.s.mem.b), antes)
        for nome, q in [('ler', {'t': T}), ('estado', {}), ('tensores', {}), ('estat', {'t': T}), ('diario', {}), ('imagem', {'t': T}), ('troca_estado', {}), ('poda_estado', {}),
                        ('buscar', {'t': T, 'cond': 'maior', 'a': 1})]:
            srv.executa(nome, q)                                                     # reads are never blocked
        segue.set()
        self.espera()
        srv.executa('desfazer', {})
        self.assertTrue(self.s.igual())

    def test_recusado_nao_grava(self):
        self.poe(troca.ARQ, {'trocas': [{'id': 't1', 'pergunta': 'p', 'original': 'o', 'nova': 'n', 'ligada': True, 'estados': []}], 'bateria': ['a'], 'base': {}, 'agora': {}, 'seq': 1})
        self.poe(areas.ARQ, {'areas': [], 'seq': 4})
        self.poe(injecao.ARQ, {'ligada': True, 'itens': {'poda:leve': True}, 'carga': '1:0'})
        foto = lambda: {a: open(a, 'rb').read() for a in (troca.ARQ, areas.ARQ, injecao.ARQ)} | {'prova': os.path.exists(prova.ARQ)}
        antes = foto()
        segue = self.segura(mapa.r_medir, {'pergunta': 'p2'}, mapa, '_mapear')
        for fn in [lambda: troca.r_ligar(None, {'id': 't1', 'ligada': 0}), lambda: troca.r_apagar(None, {'id': 't1'}), lambda: troca.r_bateria(None, {'texto': 'b'}),
                   lambda: areas.r_criar(None, dict(nome='n', dentro='d', fora='f', alvo='t05', perguntas=list('abcd'))), lambda: areas.r_apagar(None, {'id': 'x'}),
                   lambda: prova.r_julgar(None, {'chave': 'troca:t1', 'meta': 50}), lambda: injecao.r_agora(None, {})]:
            self.recusa(fn, 'in use by Mapa')
        with patch.object(pv, 'achar_processo', lambda: (1, 'm', '9')), patch.object(injecao, '_pronto', lambda: True):
            injecao._olha()                                                          # new load in the middle of a job: waits its turn, without marking the load as seen
            self.assertEqual(foto(), antes)
            segue.set()
            self.espera()
            injecao._olha()
            self.espera()
        self.assertEqual(self.le(injecao.ARQ)['carga'], '1:9')
        self.assertEqual(self.le(injecao.ARQ)['ultima']['itens'][0]['ok'], True)
        self.assertEqual(poda._ligado(poda._carrega()), 'leve')

    def test_ensaio_segura_e_solta(self):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        q = {'nome': 'c', 'forca': 0.5, 'segundos': 60}
        srv.executa('conceito_ensaio', q)
        self.assertFalse(self.s.igual())
        self.recusa(lambda: srv.executa('conceito_ensaio', q), 'Editor (trial of concept c)')
        self.recusa(lambda: srv.executa('conceito_bancada', dict(q, p_assunto='a', p_controle='b')), 'Editor (trial of concept c)')
        self.recusa(lambda: poda.r_ligar(None, {'id': 'leve', 'ligada': 1}), 'Editor (trial of concept c)')
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio()
        self.assertEqual((trabalho.ocupado(), self.s.igual(), self.s.est['editados']), ('', True, {}))
        srv.executa('por', {'t': T, 'linha': 1, 'coluna': 1, 'valor': 1})
        self.recusa(lambda: srv.executa('conceito_ensaio', q), 'differs from disk')
        self.assertEqual(trabalho.ocupado(), '')
        srv.executa('conceito_bancada', dict(q, p_assunto='a', p_controle='b'))
        self.assertEqual(trabalho.ocupado(), '')

    def test_corrida(self):
        """20 requests at the same time: one gets in, the others are refused."""
        segue, feitos, recusas = threading.Event(), [], []

        def tenta():
            try:
                trabalho.iniciar({'erro': ''}, lambda: segue.wait(10), 'X')
                feitos.append(1)
            except SystemExit as e:
                recusas.append(e.msg)
        ts = [threading.Thread(target=tenta) for _ in range(20)]
        [t.start() for t in ts], [t.join() for t in ts]
        segue.set()
        self.assertEqual((len(feitos), len(recusas)), (1, 19))

class Passo2(Base):
    H = np.array([1., -.5, .3, .8, -.2, .6, .1, -.9])

    def troca_pronta(self, *alvos):
        os.makedirs(troca.PASTA + '/estados', exist_ok=True)
        ts = []
        for i, a in enumerate(alvos):
            np.save(troca._estado_arq(f't{i}_0'), np.roll(self.H, i))
            ts.append({'id': f't{i}', 'pergunta': f'p{i}', 'original': 'o', 'nova': 'n', 'ligada': False, 'estados': [{'id': f't{i}_0', 'pos': 0, 'alvo': a, 'ref': 1, 'erro': 0}]})
        self.poe(troca.ARQ, {'trocas': ts, 'bateria': [], 'base': {'T:' + t['id']: 'o' for t in ts}, 'agora': {}, 'seq': len(ts)})

    def area_pronta(self, *toks):
        for i, _ in enumerate(toks):
            np.save(f'{areas.PASTA}/ar{i}_a.npy', self.H)
        self.poe(areas.ARQ, {'areas': [{'id': f'ar{i}', 'nome': f'area {i}', 'tok': t, 'beta': 2.0, 'pronta': True, 'ligada': False} for i, t in enumerate(toks)], 'seq': len(toks)})

    def liga(self, i, on=1):
        troca.r_ligar(None, {'id': f't{i}', 'ligada': on})
        self.espera()

    def dono(self, nome=T):
        return posse.livro(self.s).get(nome, {})

    def mudou(self, *linhas):
        """Only these rows of output.weight differ from disk."""
        d = self.s.tensores[T]
        fora = [i for i in range(VOC) if not np.array_equal(self.s.linha(i), pv.ler_disco(d, i * DIM, DIM))]
        self.assertEqual(fora, sorted(linhas))

    def por(self, linha, valor=5, t=T):
        return srv.executa('por', {'t': t, 'linha': linha, 'coluna': 2, 'valor': valor})

    def test_contas(self):
        p = posse
        self.assertEqual(p.trechos([9, 3, 4, 3]), [[3, 5], [9, 10]])
        self.assertEqual((p.trechos([]), p._junta([[0, 2]], [[2, 4], [9, 9 + 1]])), ([], [[0, 4], [9, 10]]))
        rng = np.random.default_rng(0)
        for _ in range(300):
            a, b = (set(rng.integers(0, 30, rng.integers(0, 15)).tolist()) for _ in 'ab')
            ab = lambda f, x, y: {i for t in f(p.trechos(x), p.trechos(y)) for i in range(*t)}
            self.assertEqual((ab(p._junta, a, b), ab(p._comum, a, b), ab(p._menos, a, b)), (a | b, a & b, a - b))

    def test_troca_e_editor(self):
        self.troca_pronta(5, 9)
        self.liga(0)
        self.assertEqual(self.dono(), {'Troca': [[5, 6]]})
        m = self.recusa(lambda: self.por(5), T, 'row 5', 'Troca', 'turn off the swap in the Answer swap tab')
        self.assertEqual(m, 'Part output.weight (row 5) is already edited by Troca. First, turn off the swap in the Answer swap tab.')
        self.por(20)                                                                # a disjoint row goes through
        self.assertEqual(self.dono(), {'Troca': [[5, 6]], 'Editor': [[20, 21]]})
        self.liga(1)
        self.mudou(5, 9, 20)
        self.liga('0', 0)
        self.mudou(9, 20)
        self.por(9 + 1)
        self.liga(1, 0)                                                             # the swap goes away; the owner's edit stays
        self.mudou(10, 20)
        self.assertEqual(self.dono(), {'Editor': [[10, 11], [20, 21]]})
        srv.executa('restaurar', {'t': 'tudo'})
        self.assertEqual((self.s.igual(), self.dono(), self.s.est['posse']), (True, {}, {}))

    def test_editor_dono_troca_recusa_sem_gravar(self):
        self.troca_pronta(5)
        self.por(5)
        antes = open(troca.ARQ, 'rb').read(), bytes(self.s.mem.b)
        self.recusa(lambda: troca.r_ligar(None, {'id': 't0', 'ligada': 1}), 'edited by Editor', 'restore that part in the Weight editor')
        self.assertEqual((open(troca.ARQ, 'rb').read(), bytes(self.s.mem.b), trabalho.ocupado(), troca.JOB['rodando']), (*antes, '', False))
        self.por(6)
        srv.executa('desfazer', {})
        srv.executa('desfazer', {})
        self.liga(0)
        self.mudou(5)

    def test_areas(self):
        self.troca_pronta(5)
        self.area_pronta(5, 7)
        areas.r_ligar(None, {'id': 'ar0', 'ligada': 1})
        areas.r_ligar(None, {'id': 'ar1', 'ligada': 1})
        self.assertEqual(self.dono(), {'Áreas': [[5, 6], [7, 8]]})
        self.recusa(lambda: troca.r_ligar(None, {'id': 't0', 'ligada': 1}), 'edited by Áreas', 'turn off the area in the Areas tab')
        self.assertFalse(self.le(troca.ARQ)['trocas'][0]['ligada'])
        areas.r_ligar(None, {'id': 'ar0', 'ligada': 0})
        self.mudou(7)
        self.por(30)
        areas.r_ligar(None, {'id': 'ar1', 'ligada': 0})
        self.mudou(30)
        self.recusa(lambda: self.por(5) and areas.r_ligar(None, {'id': 'ar0', 'ligada': 1}), 'edited by Editor')
        self.assertFalse(self.le(areas.ARQ)['areas'][0]['ligada'])

    def test_mapa_preserva_as_outras(self):
        """The map really measures (borrowed probes) with an area on and an edit by the owner: only the map's rows go back."""
        self.area_pronta(7)
        areas.r_ligar(None, {'id': 'ar0', 'ligada': 1})
        self.por(20)
        foto, donos = bytes(self.s.mem.b), json.loads(json.dumps(self.dono()))
        vazios = []
        self.s.mem.ao_gravar = lambda *a: vazios.append(T not in self.s.est['editados'])
        mapa.r_medir(None, {'pergunta': 'qualquer coisa'})
        self.espera()
        self.assertEqual(troca.JOB['erro'], '')
        self.assertFalse(any(vazios))                                               # 'editados' never empties midway: the model's port does not reopen
        self.assertEqual((bytes(self.s.mem.b), self.dono()), (foto, donos))
        h = np.load(glob.glob(troca.PASTA + '/estados/b_*.npy')[0])
        self.assertLess(np.abs(h - _h('qualquer coisa', 0)).max(), 0.05)             # and the state reading is still right
        self.por(SONDAS[3][0], .01)                                                      # probe taken by the owner: refuses and leaves it as is
        foto = bytes(self.s.mem.b)
        mapa.r_medir(None, {'pergunta': 'outra coisa'})
        self.espera()
        self.assertIn('edited by Editor', troca.JOB['erro'])
        self.assertEqual(bytes(self.s.mem.b), foto)

    def test_troca_criar_inteiro(self):
        self.por(20)
        troca.r_criar(None, {'pergunta': 'quem', 'nova': 't05'})
        self.espera()
        self.assertEqual(troca.JOB['erro'], '')
        t = self.le(troca.ARQ)['trocas'][0]
        self.assertTrue(self.pedir('quem', 1)[0] == 't05' and t['ligada'])
        self.assertEqual(set(self.dono()), {'Troca', 'Editor'})
        com = troca.r_perguntar(None, {'texto': 'quem'})
        self.assertTrue(com['mudou'] and com['com'].startswith('t05'))
        self.assertTrue(troca.r_estado(None, {})['trocas'][0]['ligada'])
        srv.executa('restaurar', {'t': T})                                          # restored from outside: the tab learns it is no longer on
        self.assertFalse(troca.r_estado(None, {})['trocas'][0]['ligada'])

    def poda(self, on):
        poda.r_ligar(None, {'id': 'leve', 'ligada': on})
        self.espera()

    def test_receita_nao_desfaz_poda(self):
        self.poda(1)
        self.assertEqual((poda.r_estado(None, {})['ligado'], self.dono(PODADA)), ('leve', {'Poda': [[0, 12]]}))
        for on in (1, 0):
            foto = bytes(self.s.mem.b)
            if on:
                self.assertEqual(self.recusa(lambda: receitas.r_ligar(None, {'id': 'calma', 'ligada': 1})),
                                 f'Part {PODADA} is already edited by Poda. First, turn off the pruning in the Neural pruning tab.')
            else:
                receitas.r_ligar(None, {'id': 'calma', 'ligada': 0})
            self.assertEqual(bytes(self.s.mem.b), foto)
        self.poda(0)
        self.assertTrue(self.s.igual())
        receitas.r_ligar(None, {'id': 'calma', 'ligada': 1})
        self.assertTrue(receitas._ligada('calma'))
        self.recusa(lambda: self.por(1, t=PODADA), 'edited by Receitas', 'turn off the recipe in the Recipes tab')
        self.poda(1)
        self.assertIn('There are other edited weights', troca.JOB['erro'])
        receitas.r_ligar(None, {'id': 'calma', 'ligada': 0})
        self.assertTrue(self.s.igual() and not self.dono(PODADA))

    def test_editados_vazio_e_nenhuma_posse(self):
        self.troca_pronta(5)
        self.liga(0)
        self.s.est['editados'].clear()                                              # the engine reloaded: memory is what is on disk
        self.s.mem.b[:] = self.s.disco
        self.assertEqual(self.dono(), {})
        self.por(5)
        self.assertEqual(self.dono(), {'Editor': [[5, 6]]})

    def test_estado_antigo_sem_registro(self):
        for nota, aba in [('poda: leve', 'Poda'), ('receita: calma', 'Receitas'), ('troca de respostas: 1 ligada(s)', 'Troca'), ('areas ligadas: x', 'Áreas'), ('mul 0 on whole tensor', 'Editor')]:
            self.s.est.pop('posse', None)
            self.s.est['editados'] = {PODADA: ['23/12 10:00:00 ' + nota]}
            self.assertEqual(self.dono(PODADA), {aba: [[0, 12]]})

    def test_posse_sobrevive_ao_reinicio_do_servico(self):
        self.por(5)
        self.s.est = self.le(self.s.arq_estado)
        self.assertEqual(self.dono(), {'Editor': [[5, 6]]})

    def test_desfazer_nao_passa_por_cima(self):
        self.troca_pronta(5)
        self.por(20)
        self.liga(0)
        foto = self.s.linha(5).copy()
        srv.executa('desfazer', {})
        self.mudou(5)
        self.assertTrue(np.array_equal(self.s.linha(5), foto))
        self.assertEqual(self.dono(), {'Troca': [[5, 6]]})
        srv.executa('restaurar', {'t': 'tudo'})
        srv.executa('desfazer', {})                                                 # undoing the Restore brings back the swap and its owner
        self.mudou(5)
        self.assertEqual(self.dono(), {'Troca': [[5, 6]]})

    def test_erro_do_editor_nao_deixa_posse(self):
        self.por(20)
        self.recusa(lambda: srv.executa('linha_vetor', {'t': T, 'itens': [{'linha': 5, 'vetor': [1, 2]}]}), 'the vector has 2 values')
        self.assertEqual(self.dono(), {'Editor': [[20, 21]]})

    def test_editor_todas_as_escritas(self):
        srv.executa('op', {'t': T, 'op': 'escala', 'valor': 2, 'linha': 3})
        srv.executa('linha_vetor', {'t': T, 'itens': [{'linha': 4, 'vetor': [1] * 8}]})
        self.assertEqual(self.dono(), {'Editor': [[3, 5]]})
        srv.executa('copiar', {'t': 'blk.0.ffn_down_exps.weight', 'bloco_o': 1, 'bloco_d': 2})
        self.assertEqual(self.dono('blk.0.ffn_down_exps.weight'), {'Editor': [[6, 9]]})
        srv.executa('por', {'t': 'blk.0.ssm_out.weight', 'linha': 1, 'coluna': 1, 'valor': float(self.s.linha(1, 'blk.0.ssm_out.weight')[1])})
        self.assertEqual(self.dono('blk.0.ssm_out.weight'), {})                     # nothing changed: nothing taken
        for _ in range(3):
            srv.executa('desfazer', {})
        self.assertTrue(self.s.igual() and not posse.livro(self.s))

    def test_injecao_mostra_a_recusa_no_item(self):
        self.poe(injecao.ARQ, {'ligada': True, 'itens': {'receita:calma': True, 'poda:leve': True}, 'carga': '1:0'})
        injecao.r_agora(None, {})
        self.espera()
        it = self.le(injecao.ARQ)['ultima']['itens']
        self.assertEqual(sorted(x['ok'] for x in it), [False, True])
        self.assertTrue([x for x in it if not x['ok'] and x['erro']])

# The functions as they were in regras.py and entorno.py before the unification, for comparison.
def _corrigir_base(resposta, gabarito, tipo):
    linha = resposta.strip()
    marca = re.fullmatch(r'RESPOSTA:[ \t]*([^\r\n]+)', linha, re.I)
    valor = (marca[1] if marca else linha).strip()
    envoltorios = "*`'\"“”‘’"
    valor = valor.strip(envoltorios).removesuffix('.').strip(envoltorios)
    padrao = {'int': r'-?[0-9]+', 'data': r'[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}',
              'texto': r'\w+(?: \w+)*'}[tipo]
    valido = bool(re.fullmatch(padrao, valor))
    def normal(s):
        if tipo == 'data':
            dia, mes, ano = s.split('/')
            return dia.zfill(2), mes.zfill(2), ano
        return ''.join(c for c in unicodedata.normalize('NFD', s.casefold())
                       if not unicodedata.combining(c))
    certo = valido and normal(valor) in [normal(g) for g in gabarito.split('|')]
    return dict(resposta=resposta, valor=valor, acerto=int(certo),
                formato=bool(marca and valido))


def _mcnemar_base(perdas, ganhos):
    n = perdas + ganhos
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(perdas, ganhos) + 1)) / 2**n)


def _mcnemar_entorno(ganhos, perdas):
    n = ganhos + perdas
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(ganhos, n + 1)) / 2 ** n


class Passo3(Base):
    def test_corrigir_igual_ao_da_base(self):
        rng, n = random.Random(5), 0
        moldes = ['{}', 'RESPOSTA: {}', 'resposta:{}', 'RESPOSTA: {}.', '**RESPOSTA: {}**', 'RESPOSTA: **{}**', 'RESPOSTA: "{}".', 'RESPOSTA:\n{}', 'conta\nRESPOSTA: {}', 'RESPOSTA: {}\n', 'RESPOSTA: {} reais',
                  ' {} ', '`{}`', 'RESPOSTA : {}', 'RESPOSTA: {}\nRESPOSTA: {}', '']
        for _ in range(4000):
            tipo = rng.choice(['int', 'data', 'texto'])
            faz = {'int': lambda: rng.choice(['', '-', '0', '+']) + str(rng.randrange(3000)) + rng.choice(['', '', '.0', ',5']),
                   'data': lambda: f'{rng.randrange(1, 13):{rng.choice(["", "02"])}}/{rng.randrange(1, 13):{rng.choice(["", "02"])}}/202{rng.randrange(6)}',
                   'texto': lambda: rng.choice(['Brasília', 'brasilia', 'São Paulo', 'sao  paulo', 'ÁGUA', 'guarda-chuva', '14:35', 'ovo', 'a|b'])}[tipo]
            g = {'int': lambda: str(rng.randrange(-50, 3000)), 'data': lambda: f'{rng.randrange(1, 13):02}/{rng.randrange(1, 13):02}/202{rng.randrange(6)}',
                 'texto': lambda: rng.choice(['brasilia', 'sao paulo|sampa', 'agua', 'ovo'])}[tipo]()
            v = g.split('|')[0] if rng.random() < .5 else faz()
            r = rng.choice(moldes).replace('{}', v)
            self.assertEqual(correcao.corrigir(r, g, tipo), _corrigir_base(r, g, tipo), (r, g, tipo))
            n += correcao.corrigir(r, g, tipo)['acerto']
        self.assertTrue(500 < n < 3500)                                             # the set has right and wrong answers
        self.assertIs(regras.corrigir, correcao.corrigir)

    def test_mcnemar_igual_aos_dois(self):
        for p in range(40):
            for g in range(40):
                self.assertEqual(correcao.mcnemar(p, g), _mcnemar_base(p, g))
                self.assertEqual(correcao.mcnemar(p, g, unilateral=True), _mcnemar_entorno(g, p))
        for f in ('mcnemar', 'holm', 'intervalo', 'ALFA'):
            self.assertIs(getattr(regras, f), getattr(correcao, f))
        self.assertEqual(regras.VERSAO, 2)

    def test_ordem_dos_argumentos_nos_chamadores(self):
        """8 gains and 1 loss must give a small p everywhere (swapping the order would give nearly 1)."""
        orig = [('RESPOSTA: 1', 0, 0.)] * 8 + [('RESPOSTA: 1', 1, 0.)]
        novo = [('RESPOSTA: 1', 1, 0.)] * 8 + [('RESPOSTA: 1', 0, 0.)]
        self.assertEqual(medida.pareado(orig, novo)['p'], round(10 / 512, 4))
        self.poe(entorno.PASTA + '/caderno.json', [{'id': 'm1', 'quando': 'x', 'ferramenta': 'posto', 'dados': {'tensor': 't', 'ganhou': 8, 'perdeu': 1, 'de': 9, 'original': 1, 'editado': 8}}])
        juiz._semear()
        self.assertEqual(self.le(entorno.PASTA + '/ensaios.json')[0]['p'], round(10 / 512, 4))
        with patch.object(entorno, '_expandir', lambda e: e), patch.object(entorno, 'aplicar', lambda e: ([], 1)), patch.object(entorno, 'voltar_ao_campeao', lambda n=None: []), \
                patch.object(entorno, '_medir', lambda l: {'aritmetica': [('', 1)] * 8 + [('', 0)]}), patch.object(entorno, '_base', lambda d, n: {'aritmetica': {'acertos': [0] * 8 + [1], 'respostas': [''] * 9}}), \
                patch.object(entorno, '_perguntar', lambda *a: ''), patch.object(juiz, 'ensaio', lambda t, a, c, *r: (None, c)):
            r = entorno.j_triagem({'edicoes': [{}], 'dominios': ['aritmetica'], 'n': 9})
        self.assertEqual((r['por_dominio']['aritmetica']['p_mcnemar'], r['previsao']['p']), (round(10 / 512, 4),) * 2)

    def test_entorno_usa_o_corretor_unico(self):
        self.assertEqual([entorno.confere(r, '42', 'int') for r in ('42', 'RESPOSTA: 42', 'RESPOSTA: 42 reais', '', None)], [1, 1, 0, 0, 0])
        it = {'p': '', 'g': '42', 't': 'int'}
        self.assertEqual(entorno.acerto('conta\nRESPOSTA: 42', it), 0)
        self.poe(entorno.PASTA + '/regua.json', {'modo': 'raciocinio'})
        self.assertEqual([entorno.acerto(r, it) for r in ('conta 40+2\nRESPOSTA: 42', '**RESPOSTA: 42**', 'sem linha 42', '42')], [1, 1, 0, 0])

    def test_todo_gabarito_e_aceito(self):
        """The right answer, in the requested format, scores 1 in every generator (including those of the sealed set) and level."""
        for d in [*entorno.GERADORES, 'humano']:
            for nv in entorno.NIVEIS:
                for it in entorno.itens(d, nv, 'vis', 1, 12):
                    self.assertEqual(entorno.confere('RESPOSTA: ' + it['g'].split('|')[0], it['g'], it['t']), 1, (d, it))
        for f in juiz.LACRADAS:
            for nv in entorno.NIVEIS:
                for it in juiz._itens_lacrados(f, nv, 'lacrado', 1, 12):
                    self.assertEqual(entorno.confere('RESPOSTA: ' + it['g'], it['g'], it['t']), 1, (f, it))


class Passo4(Passo2):
    """Review fixes. Inherits only the helpers: the Passo2 tests do not run again (load_tests, at the end)."""

    def suja(self, nome, *linhas):
        """Changes bytes of the rows directly in memory, as an edit would."""
        t = self.s.tensores[nome]
        lb = t['bytes'] // (t['n'] // t['dims'][0])
        for i in linhas:
            p = self.s.ende[nome] + i * lb
            self.s.mem.b[p + 1] ^= 0x55

    def fora(self, nome=T):
        return [i for a, b in posse.diferentes(self.s, nome, posse._tudo(self.s, nome)) for i in range(a, b)]

    # ------------------------------------------------ A. trial

    def ensaio(self, seg):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        real = threading.Timer
        with patch.object(srv.threading, 'Timer', lambda s, f, a=(): real(seg, f, a)):
            srv.executa('conceito_ensaio', {'nome': 'c', 'forca': 0.5, 'segundos': 60})

    def test_ensaio_temporizador_de_verdade_com_medida_e_restaurar_no_meio(self):
        self.ensaio(.6)
        self.assertEqual(posse.livro(self.s)['blk.0.ffn_down_exps.weight'], {'Editor': [[3, 6]]})
        with patch.object(entorno, '_perguntar', lambda *a, **k: 'RESPOSTA: 1'), patch.object(conhecer, '_versao', lambda: ('p', 'm')), patch.object(srv, '_uso', lambda t: np.ones((2, 3))):
            conhecer.a_perfil(None, {'dominio': 'datas', 'n': 2})
            conhecer.a_variantes(None, {'dominio': 'datas', 'n': 2})
            conhecer.a_atlas(None, {'modo': 'comparar', 'texto_a': 'a', 'texto_b': 'b'})
        self.por(20)
        srv.executa('desfazer', {})
        srv.executa('conceito_forca', {'nome': 'c', 'forca': 2})
        srv.executa('restaurar', {'t': 'tudo'})
        self.assertTrue(self.s.igual())
        self.recusa(lambda: poda.r_ligar(None, {'id': 'leve', 'ligada': 1}), 'Editor (trial of concept c)')
        self.recusa(lambda: conhecer.a_desligar(None, {'alvos': [[0, 1]], 'perguntas': ['x'], 'semente': 1}), 'Editor (trial of concept c)')
        self.por(20)
        self.espera()                                                               # the timer fires on its own
        self.assertEqual((srv.ENSAIO['info'], os.path.exists(srv.ENSAIO_ARQ)), (None, False))
        self.mudou(20)                                                              # and does not touch what the owner edited meanwhile
        self.assertEqual(set(self.s.est['editados']), {T})
        linhas = [json.loads(x)['evento'] for x in open(srv.DIARIO, encoding='utf-8')]
        self.assertEqual(linhas.count('trial restored'), 1)

    def test_medida_que_passa_do_fim_do_ensaio_herda_a_reserva(self):
        self.ensaio(60)
        conhecer._reserva('capability profile')
        self.recusa(lambda: conhecer._reserva('error signal'), 'Conhecer (capability profile)')
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio()
        self.recusa(lambda: poda.r_ligar(None, {}), 'Conhecer (capability profile)')
        conhecer.OCUPADO.release()
        self.assertEqual(trabalho.ocupado(), '')

    def test_fim_de_um_ensaio_nao_solta_o_outro(self):
        self.ensaio(60)
        velha = srv.ENSAIO['ficha']
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio(velha)
        self.ensaio(60)
        nova = srv.ENSAIO['ficha']
        srv._fim_ensaio(velha)                                                      # arrived late
        self.assertIs(trabalho.DONO, nova)
        self.assertTrue(srv.ENSAIO['info'] and os.path.exists(srv.ENSAIO_ARQ) and not self.s.igual())
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio(nova)
        self.assertTrue(self.s.igual() and trabalho.DONO is None)

    def test_ensaio_que_falha_ao_armar_solta(self):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        for alvo in ('_forca', '_diario'):
            with patch.object(srv, alvo, side_effect=ValueError('x')), self.assertRaises(ValueError):
                srv.executa('conceito_ensaio', {'nome': 'c', 'forca': 0.5, 'segundos': 60})
            self.assertEqual((trabalho.ocupado(), srv.ENSAIO['info']), ('', None))

    # ------------------------------------------------ B. grader

    def test_base_antiga_contra_corretor_novo(self):
        its = entorno.itens('aritmetica', 3, 'vis', 1, 4)
        resp = [f'RESPOSTA: {its[0]["g"]}', f'**RESPOSTA: {its[1]["g"]}**', its[2]['g'], 'RESPOSTA: x']
        self.poe(entorno.PASTA + '/base.json', {'aritmetica': {'nivel': 3, 'respostas': resp, 'acertos': [1, 1, 0, 0], 'quando': 'x'}})
        with patch.object(entorno, '_perguntar', side_effect=AssertionError('must not ask the model')):
            b = entorno._base(['aritmetica'], 4)
        self.assertEqual(b['aritmetica']['acertos'], [1, 0, 1, 0])
        self.assertEqual(self.le(entorno.PASTA + '/base.json')['aritmetica'], {'nivel': 3, 'respostas': resp, 'acertos': [1, 0, 1, 0], 'quando': 'x', 'corretor': 2})
        with patch.object(entorno, '_grava', side_effect=AssertionError('already up to date')):
            entorno._base(['aritmetica'], 4)

    def test_versao_do_corretor_nos_arquivos(self):
        with patch.object(conhecer, '_versao', lambda: ('p', 'm')):
            conhecer.registrar('x', 'f', {})
        self.poe(entorno.PASTA + '/ensaios.json', [])
        juiz.ensaio('x', {}, {'de': 1, 'original': 0, 'editado': 1, 'ganhou': 1, 'perdeu': 0, 'p': .5}, {'chance': 50}, 1, 1, None)
        with patch.object(entorno, '_responder', lambda l: [('', 0)] * len(l)):
            entorno.j_calibrar({'n': 1})
        for arq, onde in (('caderno', 0), ('ensaios', 0), ('regua', None)):
            d = self.le(f'{entorno.PASTA}/{arq}.json')
            self.assertEqual((d if onde is None else d[onde])['corretor'], 2, arq)

    # ------------------------------------------------ ownership

    def test_achados_em_milhares_de_linhas_com_trocas_ligadas(self):
        self.usa(voc=9000)
        self.poe(troca.PASTA + '/sondas.json', [(i, f'x{i}') for i in range(8900, 8917)])
        self.troca_pronta(5, 4001)
        self.liga(0)
        self.liga(1)
        linhas = np.array([i for i in range(0, 8800, 2)])                          # 4400 scattered rows (the swaps are odd)
        srv.BUSCA.update(t=T, idx=linhas * DIM + 3)
        with patch.object(srv, '_relato_antes', lambda *a, **k: {}), patch.object(srv, '_relato_depois', lambda *a, **k: {}, create=True):
            srv.executa('op', {'t': T, 'op': 'somar', 'v': 1, 'valor': 1, 'alcance': 'achados'})
        self.assertEqual(len(self.dono()['Editor']), 4400)
        t0 = time.time()
        self.liga(0, 0)
        self.assertEqual(troca.JOB['erro'], '')
        self.liga(0)
        self.liga(1, 0)
        self.liga(0, 0)
        self.assertEqual((troca.JOB['erro'], self.fora()), ('', linhas.tolist()))
        self.assertLess(time.time() - t0, 5)
        srv.executa('desfazer', {})
        self.assertTrue(self.s.igual())

    def test_estado_antigo_com_mais_de_uma_mao(self):
        self.troca_pronta(5, 9)
        self.liga(0)
        self.por(20)
        del self.s.est['posse']                                                     # as it was before installing; the last note is from the Editor
        self.assertTrue(troca.r_estado(None, {})['trocas'][0]['ligada'])
        self.assertEqual(self.dono(), {'Troca': [[5, 6]], 'Editor': [[20, 21]]})
        del self.s.est['posse']
        mapa.r_medir(None, {'pergunta': 'qualquer coisa'})
        self.espera()
        self.assertEqual((troca.JOB['erro'], self.dono()), ('', {'Troca': [[5, 6]], 'Editor': [[20, 21]]}))
        self.mudou(5, 20)
        del self.s.est['posse']
        self.liga(0, 0)
        self.mudou(20)
        self.area_pronta(7)
        srv.executa('restaurar', {'t': 'tudo'})
        self.por(20)
        areas.r_ligar(None, {'id': 'ar0', 'ligada': 1})                             # now the last note is from the area
        del self.s.est['posse']
        self.assertEqual(self.dono(), {'Áreas': [[7, 8]], 'Editor': [[20, 21]]})
        areas.r_ligar(None, {'id': 'ar0', 'ligada': 0})
        self.mudou(20)

    def quantizado(self, tipo, dim):
        s = self.usa(tipo=tipo, dim=dim, voc=40)
        disco = bytes(s.mem.b)
        self.assertEqual(self.fora(), [])
        for aba, ls in (('Troca', [3, 4, 30]), ('Editor', [6, 12])):
            posse.tomar(s, aba, T, posse.trechos(ls))
            self.suja(T, *ls[:-1])                                                  # the last one of each stays equal to disk
            s.marcar(T, 'x')
        self.assertEqual(self.fora(), [3, 4, 6])
        posse.aparar(s, 'Editor', T)
        self.assertEqual(self.dono(), {'Troca': [[3, 5], [30, 31]], 'Editor': [[6, 7]]})
        lb = s.tensores[T]['bytes'] // 40
        self.assertEqual(srv._fora_dos_outros(s, T, 0, s.tensores[T]['bytes'], self.dono()), [[0, 3 * lb], [5 * lb, 30 * lb], [31 * lb, 40 * lb]])
        with srv.Operacao(s, 'op', {'t': T}):                                       # Editor operation on row 8, keeping the whole tensor for undo
            posse.tomar(s, 'Editor', T, [[8, 9]])
            srv._gancho(s.ende[T], s.tensores[T]['bytes'])
            self.suja(T, 8)
            s.marcar(T, 'y')
        self.assertEqual(self.fora(), [3, 4, 6, 8])
        posse.devolver(s, 'Troca', T, so=[[3, 4]])                                  # the swap changes after the operation
        srv.executa('desfazer', {})
        self.assertEqual((self.fora(), self.dono()), ([4, 6], {'Troca': [[4, 5], [30, 31]], 'Editor': [[6, 7]]}))      # row 3 does not come back
        posse.devolver(s, 'Troca', T)
        posse.devolver(s, 'Editor', T)
        self.assertEqual((bytes(s.mem.b), s.est['editados'], self.dono()), (disco, {}, {}))

    def test_quantizado_q8_0(self):
        self.quantizado('Q8_0', 64)

    def test_quantizado_q4_k(self):
        self.quantizado('Q4_K', 512)

    def test_linha_que_nao_fecha_em_bloco(self):
        """The part is only taken and given back whole: ownership is never dropped without restoring."""
        s = self.usa(tipo='Q4_K', dim=100, voc=40)
        disco = bytes(s.mem.b)
        posse.tomar(s, 'Troca', T, [[3, 4]])
        s.mem.b[9] ^= 1
        s.marcar(T, 'x')
        self.assertEqual(self.dono(), {'Troca': [[0, 40]]})
        self.recusa(lambda: posse.exigir(s, 'Editor', T, [[30, 31]]), 'edited by Troca')
        posse.devolver(s, 'Troca', T, so=[[3, 4]])
        self.assertTrue(self.dono() and bytes(s.mem.b) != disco)
        posse.devolver(s, 'Troca', T)
        self.assertEqual((bytes(s.mem.b), self.dono()), (disco, {}))

    def test_carregar_e_conviver(self):
        with patch.object(srv, 'EDICOES', self.pasta + '/ed', create=True), patch.object(srv, '_arq_edicao', lambda n: self.pasta + f'/{n}.zip'):
            self.por(20)
            self.por(21)
            srv.executa('salvar', {'nome': 'e1'})
            srv.executa('restaurar', {'t': 'tudo'})
            self.troca_pronta(5, 20)
            self.area_pronta(7)
            self.liga(0)
            self.por(30)
            linha5 = self.s.linha(5).copy()
            srv.executa('carregar', {'nome': 'e1'})
            self.assertEqual(self.dono(), {'Troca': [[5, 6]], 'Editor': [[20, 22]]})
            self.mudou(5, 20, 21)                                                   # the loaded edit replaces the Editor's; the swap stays
            self.assertTrue(np.array_equal(self.s.linha(5), linha5))
            mapa.r_medir(None, {'pergunta': 'qualquer coisa'})
            self.espera()
            self.assertEqual(troca.JOB['erro'], '')
            self.recusa(lambda: troca.r_ligar(None, {'id': 't1', 'ligada': 1}), 'row 20', 'edited by Editor')
            self.liga(0, 0)
            self.mudou(20, 21)
            areas.r_ligar(None, {'id': 'ar0', 'ligada': 1})
            self.mudou(7, 20, 21)
            srv.executa('desfazer', {})                                             # undoes the load: row 30 comes back, and the area is not touched
            self.mudou(7, 30)
            self.assertEqual(self.dono(), {'Áreas': [[7, 8]], 'Editor': [[30, 31]]})
            srv.executa('restaurar', {'t': 'tudo'})
            self.troca_pronta(20)
            self.liga(0)
            foto = bytes(self.s.mem.b)
            self.recusa(lambda: srv.executa('carregar', {'nome': 'e1'}), 'edited by Troca')
            self.assertEqual(bytes(self.s.mem.b), foto)

    def test_desfazer_restaurar_com_dois_donos(self):
        self.troca_pronta(9)
        self.por(5)
        self.por(6)
        self.liga(0)
        foto, donos = bytes(self.s.mem.b), json.loads(json.dumps(self.dono()))
        srv.executa('restaurar', {'t': T})
        self.assertTrue(self.s.igual())
        srv.executa('desfazer', {})
        self.assertEqual((bytes(self.s.mem.b), self.dono()), (foto, donos))
        self.assertEqual(donos, {'Editor': [[5, 7]], 'Troca': [[9, 10]]})

    def test_conceito_confere_uma_vez_por_tensor(self):
        lista = [[0, e] for e in range(8)]
        with srv.TRAVA:
            srv._contribuicao(self.s, lista, .5, 'c')
            with patch.object(posse, 'aparar', wraps=posse.aparar) as m:
                srv._contribuicao(self.s, lista[:3], 1, 'c')
        self.assertEqual(m.call_count, 1)
        self.assertEqual(self.dono('blk.0.ffn_down_exps.weight'), {'Editor': [[9, 24]]})

    # ------------------------------------------------ reservation

    def test_atlas_sem_thread_solta(self):
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError('no thread')), patch.object(conhecer, '_atlas', lambda: None), self.assertRaises(RuntimeError):
            conhecer.a_atlas(None, {'modo': 'construir'})
        self.assertEqual((conhecer.ATLAS['rodando'], trabalho.ocupado()), (False, ''))

    def test_retomadas_esperam_a_reserva_sem_gastar_tentativa(self):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        with srv.TRAVA:
            srv._contribuicao(self.s, [[0, 1]], .5, 'c')
        self.suja('blk.0.ssm_out.weight', 2)
        self.s.marcar('blk.0.ssm_out.weight', 'entorno: x')
        self.poe(srv.ENSAIO_ARQ, {'nome': 'c'})
        self.poe(entorno.PASTA + '/andamento.json', {'tensores': ['blk.0.ssm_out.weight']})
        ficha, real, voltas = trabalho.pegar('Nomes', 'measuring'), time.sleep, []

        def dorme(s):
            voltas.append(s)
            real(.0005)
        with patch.object(trabalho.time, 'sleep', dorme):
            ts = [threading.Thread(target=f, daemon=True) for f in (entorno.ao_iniciar, gaiola._retomar)]
            [t.start() for t in ts]
            while len(voltas) < 400:                                                # far more than the 60 attempts
                real(.001)
            self.assertTrue(all(t.is_alive() for t in ts) and not self.s.igual())
            trabalho.soltar(ficha)
            [t.join(10) for t in ts]
        self.assertTrue(self.s.igual() and not os.path.exists(srv.ENSAIO_ARQ) and not os.path.exists(entorno.PASTA + '/andamento.json'))
        self.assertEqual(trabalho.ocupado(), '')
        n = []
        with patch.object(trabalho.time, 'sleep', lambda s: None):
            trabalho.insistir('X', '', lambda: n.append(1) or 1 / 0)
        self.assertEqual((len(n), trabalho.ocupado()), (60, ''))                    # real failures still have a limit

    def test_script_de_fora_segura_a_reserva(self):
        import subprocess
        p = subprocess.Popen(['sleep', '60'])
        self.addCleanup(p.kill)
        srv.executa('reserva', {'pid': p.pid, 'quem': 'Script', 'oque': 'measuring the concepts'})
        self.recusa(lambda: poda.r_ligar(None, {'id': 'leve', 'ligada': 1}), 'Script (measuring the concepts)')
        self.recusa(lambda: conhecer._reserva('profile'), 'Script')
        orig = [float(x) for x in self.s.linha(3)]
        for v in ([1.] * DIM, orig):                                                # borrows and gives back, as an outside measuring script does
            srv.executa('linha_vetor', {'t': T, 'itens': [{'linha': 3, 'vetor': v, 'modo': 'fixar'}]})
        srv.executa('restaurar', {'t': T})
        srv.executa('reserva', {'pid': p.pid, 'soltar': 1})
        self.assertEqual((trabalho.ocupado(), self.s.igual()), ('', True))
        srv.executa('reserva', {'pid': p.pid, 'quem': 'Script'})
        p.kill()
        p.wait()
        self.assertEqual(trabalho.ocupado(), '')                                    # a dead script holds nothing
        trabalho.soltar(trabalho.pegar('Nomes'))


class Ligar(unittest.TestCase):
    def test_todos_os_modulos(self):
        mods = [entorno, conhecer, caminho, medida, juiz, gaiola, troca, mapa, nomes, areas, prova, receitas, triagem, poda, injecao]
        with tempfile.TemporaryDirectory() as p, patch.object(threading.Thread, 'start', lambda self: None), patch.object(pv.Memoria, 'gravar', pv.Memoria.gravar), \
                patch.object(gaiola, 'CHAVE_ARQ', p + '/chave'), patch.object(gaiola, 'REG', p + '/reg'), patch.object(entorno, 'PASTA', p + '/entorno'):
            for m in mods:
                with patch.object(m, 'SRV', None):
                    m.ligar(srv)
                    self.assertIs(m.SRV, srv)
                if hasattr(m, 'rotas'):
                    for nome, fn in m.rotas().items():
                        self.assertIs(srv.ROTAS[nome], fn)
        self.assertLessEqual(srv.ESCREVE, set(srv.ROTAS) & srv.SO_DONO)


def load_tests(carga, testes, _):
    """Each class runs only the tests written in it."""
    s = unittest.TestSuite()
    for c in (Ligar, Passo1, Passo2, Passo3, Passo4):                       # Ligar first: it is what puts the tab routes in SEM_TRAVA
        s.addTests(c(n) for n in carga.getTestCaseNames(c) if n in vars(c))
    return s


if __name__ == '__main__':
    unittest.main(warnings='ignore')
