"""All the panel tests, no model needed.

  tests.py                 runs every group, each in its own process
  tests.py GROUP [TEST]    runs one group (or one test, e.g. tests.py partial_load Servidor.test_registro)"""
import contextlib
import copy
import collections
import glob
import importlib.util
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unicodedata
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import live_weights as pv
import measurements
import sandbox
import tabs
import model_tabs
import live_weights_server as srv


class _Mod:
    """A module from before the files were joined, seen inside the file it went to: reading, setting and deleting names acts on that file."""
    def __init__(self, nome, arq, nomes):
        self.__dict__.update(__name__=nome, _arq=arq, _nomes=nomes)

    def _novo(self, nome):
        if nome not in self._nomes:
            raise AttributeError(nome)
        return self._nomes[nome]

    def __getattr__(self, nome):
        return getattr(self._arq, self._novo(nome))

    def __setattr__(self, nome, v):
        setattr(self._arq, self._novo(nome), v)

    def __delattr__(self, nome):
        delattr(self._arq, self._novo(nome))


_MODS = {
    'steering': (tabs, {'ARQ': 'steering_ARQ', 'PASTA': 'steering_PASTA', 'SRV': 'steering_SRV', '_carrega': '_steering_carrega', '_criar': '_steering_criar', '_salva': '_steering_salva', 'glob': 'glob', 'ligar': 'steering_ligar', 'os': 'os', 'r_apagar': 'steering_r_apagar', 'r_criar': 'steering_r_criar', 'r_estado': 'steering_r_estado', 'r_ligar': 'steering_r_ligar', 'resolve': 'resolve', 'rotas': 'steering_rotas', 'time': 'time'}),
    'caminho': (measurements, {'SRV': 'caminho_SRV', '_original': '_original', '_responder': '_caminho_responder', 'a_pular': 'a_pular', 'ligar': 'caminho_ligar', 'os': 'os', 'rotas': 'caminho_rotas', 'time': 'time'}),
    'conhecer': (measurements, {'ATLAS': 'ATLAS', 'OCUPADO': 'OCUPADO', 'SRV': 'conhecer_SRV', '_atlas': '_atlas', '_reserva': '_reserva', '_versao': '_versao', 'a_atlas': 'a_atlas', 'a_desligar': 'a_desligar', 'a_perfil': 'a_perfil', 'a_sinal': 'a_sinal', 'a_variantes': 'a_variantes', 'ligar': 'conhecer_ligar', 'math': 'math', 'os': 'os', 'random': 'random', 'registrar': 'registrar', 'rotas': 'conhecer_rotas', 'threading': 'threading', 'time': 'time', 'urllib': 'urllib'}),
    'correcao': (pv, {'ALFA': 'ALFA', 'VERSAO': 'VERSAO', 'corrigir': 'corrigir', 'holm': 'holm', 'intervalo': 'intervalo', 'math': 'math', 'mcnemar': 'mcnemar'}),
    'agent_sandbox': (measurements, {'GERADORES': 'GERADORES', 'JOB': 'JOB', 'NIVEIS': 'NIVEIS', 'PASTA': 'PASTA', 'ROTULO': 'ROTULO', 'SRV': 'agent_sandbox_SRV', 'TAREFAS': 'TAREFAS', '_base': '_base', '_expandir': '_expandir', '_grava': '_grava', '_le': '_le', '_medir': '_medir', '_perguntar': '_perguntar', '_responder': '_agent_sandbox_responder', 'a_iniciar': 'a_iniciar', 'acerto': 'acerto', 'ao_iniciar': 'ao_iniciar', 'aplicar': 'aplicar', 'confere': 'confere', 'itens': 'itens', 'j_calibrar': 'j_calibrar', 'j_triagem': 'j_triagem', 'ligar': 'agent_sandbox_ligar', 'modo': 'modo', 'nivel': 'nivel', 'os': 'os', 'random': 'random', 'regua': 'regua', 'rotas': 'agent_sandbox_rotas', 'threading': 'threading', 'time': 'time', 'voltar_ao_campeao': 'voltar_ao_campeao'}),
    'persistent_edits': (tabs, {'ARQ': 'persistent_edits_ARQ', 'PASTA': 'persistent_edits_PASTA', 'SRV': 'persistent_edits_SRV', '_carrega': '_persistent_edits_carrega', '_olha': '_olha', '_pronto': '_pronto', '_salva': '_persistent_edits_salva', 'ligar': 'persistent_edits_ligar', 'os': 'os', 'r_agora': 'r_agora', 'r_estado': 'persistent_edits_r_estado', 'rotas': 'persistent_edits_rotas', 'threading': 'threading', 'time': 'time', 'urllib': 'urllib'}),
    'grader': (measurements, {'LACRADAS': 'LACRADAS', 'SRV': 'grader_SRV', '_aplicar': '_aplicar', '_itens_lacrados': '_itens_lacrados', '_semear': '_semear', 'a_controles': 'a_controles', 'ensaio': 'ensaio', 'ligar': 'grader_ligar', 'math': 'math', 'random': 'random', 'rotas': 'grader_rotas', 'time': 'time'}),
    'state_map': (tabs, {'SRV': 'state_map_SRV', '_mapear': '_mapear', 'glob': 'glob', 'ligar': 'state_map_ligar', 'os': 'os', 'r_estado': 'state_map_r_estado', 'r_medir': 'state_map_r_medir', 'rotas': 'state_map_rotas'}),
    'medida': (measurements, {'SRV': 'medida_SRV', 'ligar': 'medida_ligar', 'math': 'math', 'pareado': 'pareado', 'pedir': 'pedir', 'responder': 'responder', 'urllib': 'urllib'}),
    'tensor_names': (tabs, {'ARQ': 'tensor_names_ARQ', 'PASTA': 'tensor_names_PASTA', 'SRV': 'tensor_names_SRV', '_carrega': '_tensor_names_carrega', '_publicar_regras': '_publicar_regras', '_rodar_regras': '_rodar_regras', '_salva': '_tensor_names_salva', 'ligar': 'tensor_names_ligar', 'math': 'math', 'os': 'os', 'r_camadas': 'tensor_names_r_camadas', 'r_estado': 'tensor_names_r_estado', 'r_regras': 'r_regras', 'r_rodar': 'r_rodar', 'rotas': 'tensor_names_rotas', 'threading': 'threading', 'time': 'time'}),
    'expert_pruning': (tabs, {'ARQ': 'expert_pruning_ARQ', 'NIVEIS': 'NIVEIS', 'PASTA': 'expert_pruning_PASTA', 'SRV': 'expert_pruning_SRV', '_carrega': '_expert_pruning_carrega', '_ligado': '_ligado', '_poe': '_expert_pruning_poe', 'ligar': 'expert_pruning_ligar', 'os': 'os', 'r_estado': 'expert_pruning_r_estado', 'r_ligar': 'expert_pruning_r_ligar', 'rotas': 'expert_pruning_rotas'}),
    'posse': (pv, {'_comum': '_comum', '_junta': '_junta', '_menos': '_menos', '_tudo': '_tudo', 'aparar': 'aparar', 'copy': 'copy', 'de': 'de', 'devolver': 'devolver', 'diferentes': 'diferentes', 'exigir': 'exigir', 'livro': 'livro', 'restaurar': 'posse_restaurar', 'tomar': 'tomar', 'trechos': 'trechos'}),
    'validation': (tabs, {'ARQ': 'validation_ARQ', 'PASTA': 'validation_PASTA', 'SRV': 'validation_SRV', '_carrega': '_validation_carrega', '_salva': '_validation_salva', 'ligar': 'validation_ligar', 'os': 'os', 'r_estado': 'validation_r_estado', 'r_julgar': 'r_julgar', 'rotas': 'validation_rotas', 'time': 'time', 'urllib': 'urllib'}),
    'presets': (tabs, {'ARQ': 'presets_ARQ', 'PASTA': 'presets_PASTA', 'SRV': 'presets_SRV', '_carrega': '_presets_carrega', '_ligada': '_ligada', '_medir': '_presets_medir', '_poe': '_presets_poe', '_salva': '_presets_salva', 'ligar': 'presets_ligar', 'os': 'os', 'r_estado': 'presets_r_estado', 'r_ligar': 'presets_r_ligar', 'r_medir': 'presets_r_medir', 'rotas': 'presets_rotas', 'time': 'time', 'urllib': 'urllib'}),
    'regras': (measurements, {'ALFA': 'ALFA', 'COLAPSO': 'COLAPSO', 'DESCONHECIDO': 'DESCONHECIDO', 'INC': 'INC', 'INCOMPLETO': 'INCOMPLETO', 'MAIS': 'MAIS', 'MENOS': 'MENOS', 'PAPEIS': 'PAPEIS', 'PEQUENA': 'PEQUENA', 'RestauracaoFalhou': 'RestauracaoFalhou', 'SEM': 'SEM', 'TRIAGEM': 'TRIAGEM', 'TempoEsgotado': 'TempoEsgotado', 'VERSAO': 'VERSAO', 'chave': 'chave', 'corrigir': 'corrigir', 'gerar_perfil': 'gerar_perfil', 'holm': 'holm', 'intervalo': 'intervalo', 'intervir': 'intervir', 'math': 'math', 'mcnemar': 'mcnemar', 'os': 'os', 'papel': 'papel', 'plano': 'plano', 'protocolo': 'protocolo', 'resultados': 'resultados', 'salvar': 'salvar', 'shutil': 'shutil', 'time': 'time'}),
    'outlier_scan': (tabs, {'ARQ': 'outlier_scan_ARQ', 'PASTA': 'outlier_scan_PASTA', 'SRV': 'outlier_scan_SRV', '_api': '_outlier_scan_api', '_base': '_base', '_carrega': '_outlier_scan_carrega', '_salva': '_outlier_scan_salva', '_varrer': '_varrer', 'ligar': 'outlier_scan_ligar', 'os': 'os', 'r_estado': 'outlier_scan_r_estado', 'r_varrer': 'r_varrer', 'rotas': 'outlier_scan_rotas', 'time': 'time', 'urllib': 'urllib'}),
    'answer_edit': (tabs, {'ARQ': 'answer_edit_ARQ', 'JOB': 'JOB', 'PASTA': 'answer_edit_PASTA', 'SRV': 'answer_edit_SRV', 'T': 'T', '_aplicar': '_answer_edit_aplicar', '_carrega': '_answer_edit_carrega', '_criar': '_answer_edit_criar', '_estado_arq': '_estado_arq', '_grava': '_grava', '_reaplicar': '_reaplicar', '_salva': '_answer_edit_salva', '_tok': '_tok', 'glob': 'glob', 'ligar': 'answer_edit_ligar', 'medir': 'medir', 'os': 'os', 'r_apagar': 'answer_edit_r_apagar', 'r_bateria': 'r_bateria', 'r_criar': 'answer_edit_r_criar', 'r_estado': 'answer_edit_r_estado', 'r_ligar': 'answer_edit_r_ligar', 'r_perguntar': 'r_perguntar', 'rotas': 'answer_edit_rotas', 'time': 'time', 'urllib': 'urllib'}),
}
_MODS = {m: _Mod(m, *x) for m, x in _MODS.items()}
_mod = _MODS.__getitem__


def _trecho(nome):
    """the text that used to be the file `nome` (x.py or x.html), cut from the joined file"""
    if nome.endswith('.html'):
        return srv._pagina(nome).decode()
    for arq in sorted(glob.glob(os.path.join(srv.AQUI, '*.py'))):
        p = re.split(r'(?m)^# ===== (\w+) \(\w+ \w+\.py\) =====$', open(arq, encoding='utf-8').read())
        if nome[:-3] in p[1::2]:
            return p[p.index(nome[:-3]) + 1]
    raise FileNotFoundError(nome)


# ===== teste_regras (was teste_regras.py) =====
"""Protocol tests with the real generators and simulated memory."""

class ModeloFalso:
    identidade = ['fake GGUF']
    def __init__(self):
        self.plano = {str(i): dict(papel=f'Camada {i} · estado', alvos=[f'blk.{i}.ssm_out.weight'])
                      for i in range(11)}
        self.mem = {}
        self.falhar = True
        self.chamadas = self.escolhas = 0

    def conferir(self, alvo, zero):
        if bool(self.mem.get(alvo)) != zero:
            raise ValueError('Read-back mismatch')

    def zerar(self, alvo):
        self.mem[alvo] = True
        if self.falhar:
            self.falhar = False
            raise IOError('Partial write')

    def restaurar(self, alvo):
        self.mem.pop(alvo)

    def responder(self, it):
        self.chamadas += 1
        if self.mem or sum(it['p'].encode()) % 2:
            return ''
        return 'RESPOSTA: '+it['g'].split('|')[0]

    def escolher(self, efeito):
        self.escolhas += 1
        return 'texto fora da lista'


class Testes(unittest.TestCase):
    def test_gravacao_nao_passa_do_bloco(self):
        """Imitates amdgpu: two blocks out of order, and each 4 KB request copied in a straight line from its first byte."""
        B = 4 * 4096
        fisica, onde = bytearray(3 * B), {0: 0, 1: 2 * B}                                      # block 1 of the tensor is not the next one: the neighbor lives there
        def pedacos(end, n):
            while n:
                k = min(n, 4096)
                if k == 4096:
                    yield onde[end // B] + end % B, k                                           # the defect: does not see the end of the block
                else:
                    a = min(k, B - end % B)
                    yield onde[end // B] + end % B, a
                    if k > a:
                        yield onde[end // B + 1], k - a
                end, n = end + k, n - k
        def pwrite(fd, d, end):
            q = 0
            for p, k in pedacos(end, len(d)):
                fisica[p:p + k] = d[q:q + k]
                q += k
            return q
        m = pv.Memoria.__new__(pv.Memoria)
        m.fd = -1
        with patch.object(pv.os, 'pwrite', pwrite), patch.object(pv.os, 'pread', lambda fd, n, end: b''.join(fisica[p:p + k] for p, k in pedacos(end, n))):
            for ini, n in ((0, 2 * B), (100, 2 * B - 100), (B - 3096, 4096), (B - 5000, 9001), (B - 10, 20), (B - 1, 4097), (7, 3)):
                fisica[:] = b'v' * len(fisica)
                d = bytes(i % 251 for i in range(n))
                m.gravar(ini, d)
                self.assertEqual(fisica[B:2 * B], b'v' * B, ('the neighbor changed', ini, n))
                peca = fisica[:B] + fisica[2 * B:]
                self.assertEqual(bytes(peca), b'v' * ini + d + b'v' * (2 * B - ini - n), (ini, n))
                self.assertEqual(m.ler(ini, n), d)

    def test_estatistica(self):
        for perdas, ganhos, p in [(0,0,1), (5,0,.0625), (1,7,.0703125), (2,2,1)]:
            self.assertEqual(measurements.mcnemar(perdas, ganhos), p)
            self.assertEqual(measurements.mcnemar(ganhos, perdas), p)
        self.assertEqual(measurements.holm(dict(a=.01,b=.024,c=.1)), {'a','b'})
        self.assertEqual(measurements.holm(dict(a=.017,b=.018,c=.019)), set())
        lo, hi = measurements.intervalo(0,0,120)
        self.assertAlmostEqual(hi, 100*(1-.025**(1/120)))
        self.assertAlmostEqual(lo,-hi)
        self.assertGreater(measurements.intervalo(0,0,15)[1],10)
        self.assertLess(measurements.intervalo(30,2,120)[1],0)
        lo, hi = measurements.intervalo(275,275,1100)        # large battery: the integer tail used to overflow
        self.assertAlmostEqual(lo,-hi)
        self.assertTrue(4 < hi < 7)

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'dossie.txt').exists(), 'dossie.txt is not part of this repository')
    def test_nomes(self):
        texto = (Path(__file__).resolve().parents[1]/'dossie.txt').read_text('utf8')
        tipos = set(re.findall(r'^- ([\w.]+) \| nome:', texto, re.M))
        self.assertEqual(len(tipos),47)
        for k in tipos | {'ffn_up','ffn_down','ffn_gate'}:
            self.assertNotEqual(measurements.papel(k),measurements.DESCONHECIDO,k)
        self.assertEqual(measurements.papel('novo'),measurements.DESCONHECIDO)
        nomes = list(measurements.PAPEIS.values())+[measurements.DESCONHECIDO,measurements.SEM,measurements.INCOMPLETO,measurements.TRIAGEM,measurements.INC,measurements.PEQUENA,
                                         measurements.MAIS,measurements.MENOS,measurements.COLAPSO,'Camada 47 · atenção','Camada 0 · estado']
        nomes += [f'{e} em {a.lower()}' for e in (measurements.MAIS,measurements.MENOS) for a in measurements.ROTULO.values()]
        for nome in nomes:
            self.assertLessEqual(len(nome.split()),6,nome)

    def test_corretor(self):
        for resposta, g, tipo, acerto, formato in [
                ('RESPOSTA: 4,2','42','int',0,False), ('RESPOSTA: 420','42','int',0,True),
                ('42','42','int',1,False), ('RESPOSTA: 42 reais','42','int',0,False),
                ('RESPOSTA: Canberra','camberra|canberra','texto',1,True),
                ('RESPOSTA: Cidadãos','cidadaos','texto',1,True),
                ('Resposta: **5/03/2024**.', '05/03/2024','data',1,True),
                ('resposta: `5/3/2024.`','05/03/2024','data',1,True),
                ('Resposta: "42".','42','int',1,True),
                ('Resposta: 1.234','1234','int',0,False),
                ('Resposta: 5/03/2024 hoje','05/03/2024','data',0,False)]:
            v = measurements.corrigir(resposta,g,tipo)
            self.assertEqual((v['acerto'],v['formato']),(acerto, formato))

    def test_plano(self):
        nomes = [f'blk.{i}.ssm_out.weight' for i in reversed(range(48))]
        s = SimpleNamespace(tensores={k:{'tipo':'F32'} for k in nomes}, ende=nomes)
        p = measurements.plano(s,['ssm_out.weight'],{'F32'})
        self.assertEqual(p['ssm_out.weight']['alvos'],[nomes[47-i] for i in (6,18,30,42)])
        self.assertEqual(len(p),49)

    def test_restauracao_incorreta(self):
        m = ModeloFalso()
        m.falhar = False
        with patch.object(m, 'restaurar', lambda alvo: None):
            with self.assertRaises(measurements.RestauracaoFalhou):
                measurements.intervir(m, ['a', 'b'], lambda: None)

    def test_decisoes(self):
        def tabela(p, g, m, n):
            return dict(n=n, perdas=p, ganhos=g, original=m+p, atual=m+g,
                        D=100*(g-p)/n, p=measurements.mcnemar(p,g))
        a = tabela(5,0,1,7)
        b = tabela(8,0,1,15)
        c = {'A':dict(total=tabela(18,0,12,56), assuntos={'datas':a}),
             'B':dict(total=tabela(32,0,30,120), assuntos={'datas':b})}
        d = dict(plano={'0':dict(papel='Camada 0 · estado',alvos=['a'])},
                 condicoes={'0':c}, medidas={}, controles={}, niveis={'datas':{'apto':True}}, frases={})
        def efeito():
            return measurements.resultados(d)[0]['0']['nome']
        self.assertEqual(efeito(), measurements.MENOS)
        c['C'] = dict(assunto='datas', total=tabela(18,0,18,60))
        self.assertEqual(efeito(), 'Menos acertos em dates')
        d['niveis']['datas']['apto'] = False
        self.assertEqual(efeito(), measurements.MENOS)
        d['controles']['10'] = dict(total=dict(D=30))
        self.assertEqual(efeito(), measurements.INC)
        d['controles'].clear()
        c['B']['total'] = tabela(0,0,50,120)
        self.assertEqual(efeito(), measurements.PEQUENA)
        c['A']['total'] = tabela(0,8,20,56)
        c['B']['total'] = tabela(0,32,30,120)
        self.assertEqual(efeito(), measurements.MAIS)
        del c['B']
        self.assertEqual(efeito(), measurements.TRIAGEM)
        d['plano']['0']['alvos'] = []
        d['condicoes'].clear()
        self.assertEqual(efeito(), measurements.SEM)

    def test_c_com_retomada(self):
        m = ModeloFalso()
        m.falhar = False
        m.plano = dict(list(m.plano.items())[:2])
        vistos = {}
        def responder(it):
            assunto = it['assunto']
            indice = vistos.setdefault(assunto, {})
            pos = indice.setdefault(it['p'], len(indice))
            if (m.mem and assunto == 'datas') or pos % 5 >= 3:
                return ''
            return it['g'].split('|')[0]
        def parar(texto, pct):
            if texto.startswith('Batch C'):
                raise measurements.TempoEsgotado()
        with tempfile.TemporaryDirectory() as pasta, patch.object(m, 'responder', responder):
            arquivo = Path(pasta)/'regras.json'
            d = measurements.protocolo(m, arquivo, passo=parar)
            for res in d['resultados'].values():
                self.assertEqual(res['efeito'], measurements.MENOS)
            d = measurements.protocolo(m, arquivo)
            for res in d['resultados'].values():
                self.assertEqual(res['efeito'], measurements.MENOS+' em dates')
            self.assertEqual(len(d['medidas']['C/datas']['respostas']), 60)

    def test_tres_invalidas(self):
        m = ModeloFalso()
        def responder(it):
            if m.mem:
                raise OSError('API unavailable')
            return ''
        with tempfile.TemporaryDirectory() as pasta, patch.object(m, 'responder', responder):
            arquivo = Path(pasta)/'regras.json'
            with self.assertRaisesRegex(RuntimeError, 'Three invalid conditions in a row'):
                measurements.protocolo(m, arquivo)
            self.assertEqual(len(json.loads(arquivo.read_text('utf8'))['condicoes']), 3)

    @unittest.skipUnless(importlib.util.find_spec('formas'), 'the formas module is not part of this repository')
    def test_integracao(self):
        import formas
        m = ModeloFalso()
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            d = measurements.protocolo(m,pasta/'regras.json', minutos=0)
            self.assertEqual(m.chamadas,0)
            self.assertFalse(m.mem)
            humano = dict(por='humano', nome='My name')
            with patch.object(tabs,'tensor_names_ARQ',str(pasta/'nomes.json')), patch.object(tabs,'tensor_names_PASTA',pasta):
                tabs._tensor_names_salva(dict(nomes={},camadas={'0':humano}))
                original = Path(tabs.tensor_names_ARQ).read_bytes()
                tabs._publicar_regras(d)
                tabs._publicar_regras(d)
                self.assertEqual((pasta/'nomes.json.antes-regras').read_bytes(), original)
                self.assertEqual(tabs._tensor_names_carrega()['camadas']['0'],humano)
            with patch.object(formas,'PASTA',pasta), patch.object(formas,'_perfis',return_value={'27B':{}}), patch.object(formas,'_tensores',return_value=['blk.2.ffn_down.weight']):
                (pasta/'nomes_27B.json').write_bytes(b'{}')
                measurements.gerar_perfil('27B')
                measurements.gerar_perfil('27B')
                self.assertEqual((pasta/'nomes_27B.json.antes-regras').read_bytes(), b'{}')
                self.assertEqual(json.loads((pasta/'nomes_27B.json').read_text('utf8'))['nomes'],
                                 {'ffn_down.weight':[measurements.papel('ffn_down'),measurements.SEM]})

    def test_orcamento_de_triagem(self):
        m = ModeloFalso()
        tempo = [0.]
        original = m.responder
        def responder(item):
            tempo[0] += 1
            return original(item)
        def progresso(texto, pct):
            if texto == 'Original 2, batch A':
                tempo[0] = 6000 - 90
        with tempfile.TemporaryDirectory() as pasta, patch.object(m, 'responder', responder):
            with patch.object(measurements.time, 'monotonic', side_effect=lambda: tempo[0]):
                d = measurements.protocolo(m, Path(pasta)/'regras.json', minutos=100, passo=progresso)
            self.assertTrue(d['medidas']['A2']['ok'])
            self.assertEqual(d['intervencoes'], 0)
            self.assertTrue(m.falhar)

    def test_orcamento_de_confirmacao(self):
        m = ModeloFalso()
        m.falhar = False
        tempo = [0.]
        responder = m.responder
        def resposta(item):
            tempo[0] += 1
            return responder(item)
        def progresso(texto, pct):
            if texto == 'Original 2, batch B':
                tempo[0] = 6000 - 170
        with tempfile.TemporaryDirectory() as pasta:
            arq = Path(pasta)/'regras.json'
            with patch.object(measurements.time, 'monotonic', side_effect=lambda: tempo[0]), patch.object(m, 'responder', resposta):
                d = measurements.protocolo(m, arq, minutos=100, passo=progresso)
            self.assertTrue(all(x['efeito']==measurements.TRIAGEM for x in d['resultados'].values()))
            self.assertFalse(m.mem)
            d = measurements.protocolo(m, arq)
            self.assertEqual(d['resumo']['confirmadas'],11)

    def test_protocolo(self):
        with tempfile.TemporaryDirectory() as pasta:
            arq = Path(pasta)/'regras.json'
            m = ModeloFalso()
            d = measurements.protocolo(m,arq)
            self.assertFalse(m.mem)
            self.assertEqual(d['resultados']['0']['efeito'],measurements.INCOMPLETO)
            self.assertEqual(d['resultados']['1']['efeito'],measurements.COLAPSO)
            self.assertEqual(d['resumo']['confirmadas'],10)
            self.assertEqual(len(d['controles']),2)
            self.assertEqual(d['frases']['1'],'contagem')
            a = d['condicoes']['1']['A']
            self.assertEqual((a['total']['n'],a['assuntos']['humano']['n']),(56,8))
            self.assertEqual(len(d['condicoes']['1']['B']['respostas']),120)
            self.assertEqual(len(d['itens']),len({x['p'] for x in d['itens'].values()}))
            d = measurements.protocolo(m,arq)
            self.assertEqual(d['resumo']['confirmadas'],11)
            antes = m.chamadas
            measurements.protocolo(m,arq)
            self.assertEqual((m.chamadas,m.escolhas),(antes,11))
            self.assertEqual(json.loads(arq.read_text('utf8'))['resumo']['ruido'],0)


# ===== teste_unificacao (was teste_unificacao.py) =====
"""Tests of the unification (single reservation, ownership of parts, single grader). No model, no GPU, no network:
the GGUF is a small file, the memory is a bytearray, and the "model" is softmax(output.weight . h)."""

T = tabs.T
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


class teste_unificacao_Sessao(pv.Sessao):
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


class teste_unificacao_Base(unittest.TestCase):
    def usa(self, **k):
        """Another fake session (larger vocabulary, quantized tensor)."""
        self.s = srv.SES['s'] = teste_unificacao_Sessao(self.pasta, **k)
        self.s.mem.ao_gravar = srv._gancho
        return self.s

    def setUp(self):
        self.pasta = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        s = self.usa()
        pv.DONO = None
        srv.HIST.clear()
        ps = [patch.object(srv, 'sessao', lambda: self.s), patch.object(srv, 'DIARIO', self.pasta + '/diario.jsonl'), patch.object(srv, 'ENSAIO_ARQ', self.pasta + '/ensaio.json'),
              patch.object(srv, 'CONCEITOS', self.pasta + '/conceitos'), patch.object(measurements, 'pedir', self.pedir), patch.object(srv, '_pedir', self.pedir_curto),
              patch.object(tabs, '_tok', lambda x: [int(i) for i in re.findall(r't(\d\d)', x)]), patch.object(pv, 'fim', self.fim)]
        for m in (_mod('answer_edit'), _mod('steering'), _mod('expert_pruning'), _mod('presets'), _mod('validation'), _mod('outlier_scan'), _mod('persistent_edits'), _mod('tensor_names'), _mod('agent_sandbox')):
            p = os.path.join(self.pasta, m.__name__)
            os.makedirs(p)
            ps.append(patch.object(m, 'PASTA', p))
            if hasattr(m, 'ARQ'):
                ps.append(patch.object(m, 'ARQ', os.path.join(p, os.path.basename(m.ARQ))))
        for m in (_mod('answer_edit'), _mod('steering'), _mod('expert_pruning'), _mod('presets'), _mod('validation'), _mod('outlier_scan'), _mod('persistent_edits'), _mod('tensor_names'), _mod('agent_sandbox'), _mod('conhecer'), _mod('caminho'), _mod('grader'), _mod('state_map'), _mod('medida'), sandbox):
            ps.append(patch.object(m, 'SRV', srv))
        for p in ps:
            p.start()
            self.addCleanup(p.stop)
        self.poe(tabs.expert_pruning_ARQ, {'total': 9, 'medido': '', 'perfis': [{'id': 'leve', 'nome': 'Light pruning', 'faz': '', 'cortes': CORTES, 'novas': [], 'gerais': []}]})
        self.poe(tabs.answer_edit_PASTA + '/sondas.json', SONDAS)
        tabs.JOB.update(rodando=False, passo='', pct=0, erro='', fim='')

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
            if pv.DONO is None:
                return
            time.sleep(0.01)
        self.fail('the reservation got stuck: ' + pv.ocupado())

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


class Passo1(teste_unificacao_Base):
    def test_filas_diferentes_nao_rodam_juntas(self):
        casos = [('Nomes (measuring with the rules)', tabs.r_regras, {}, tabs, '_rodar_regras'),
                 ('Mapa (reading one state)', tabs.state_map_r_medir, {'pergunta': 'p'}, tabs, '_mapear'),
                 ('Triagem (scan)', tabs.r_varrer, {}, tabs, '_varrer'),
                 ('Poda (turning pruning on or off)', tabs.expert_pruning_r_ligar, {'id': 'leve', 'ligada': 1}, tabs, '_expert_pruning_poe')]
        outros = [lambda: measurements.a_perfil(None, {'dominio': 'datas'}), lambda: measurements.a_sinal(None, {'pergunta': 'x'}),
                  lambda: measurements.a_pular(None, {'camadas': [0], 'n': 2}), lambda: measurements.a_iniciar(None, {'tarefa': 'medir'}),
                  lambda: tabs.presets_r_ligar(None, {'id': 'calma', 'ligada': 1}), lambda: tabs.steering_r_ligar(None, {'id': 'x', 'ligada': 1}),
                  lambda: tabs.r_perguntar(None, {'texto': 'oi'}), lambda: measurements.a_controles(None, {}), lambda: tabs.r_varrer(None, {}),
                  lambda: tabs.expert_pruning_r_ligar(None, {}), lambda: tabs.r_rodar(None, {}), lambda: tabs.answer_edit_r_criar(None, {'pergunta': 'a', 'nova': 'b'})]
        for quem, rota, q, alvo, fn in casos:
            segue = self.segura(rota, q, alvo, fn)
            hora = pv.DONO['hora']
            for o in outros:
                self.assertEqual(self.recusa(o), f'The weights are in use by {quem} since {hora}.')
            self.assertTrue(tabs.JOB['rodando'])
            segue.set()
            self.espera()
            self.assertFalse(tabs.JOB['rodando'])
            patch.stopall()
            self.doCleanups()
            self.setUp()
        self.assertTrue(self.s.igual())

    def test_entorno_e_conhecer_seguram_os_outros(self):
        segue = threading.Event()
        with patch.dict(measurements.TAREFAS, medir=lambda q: segue.wait(20)):
            measurements.a_iniciar(None, {'tarefa': 'medir'})
            self.recusa(lambda: tabs.answer_edit_r_criar(None, {'pergunta': 'a', 'nova': 't05'}), 'Entorno (medir)')
            self.recusa(lambda: srv.executa('por', {'t': T, 'linha': 1, 'coluna': 1, 'valor': 1}), 'Entorno (medir)')
            self.assertEqual({k: measurements.JOB.get(k) for k in ('nome', 'rodando', 'feito', 'total')}, dict(nome='medir', rodando=True, feito=0, total=0))
            segue.set()
            self.espera()
        self.assertFalse(measurements.JOB['rodando'])
        self.assertTrue(measurements.JOB['resultado'])
        measurements._reserva('capability profile')
        self.recusa(lambda: measurements.a_iniciar(None, {'tarefa': 'medir'}), 'Conhecer (capability profile)')
        measurements.OCUPADO.release()
        self.assertEqual(pv.ocupado(), '')

    def test_solta_depois_de_erro(self):
        def quebra(*a):
            raise ValueError('broke')
        for alvo, fn, rota, q in [(tabs, '_answer_edit_criar', tabs.answer_edit_r_criar, {'pergunta': 'a', 'nova': 't05'}), (tabs, '_expert_pruning_poe', tabs.expert_pruning_r_ligar, {}),
                                  (tabs, '_varrer', tabs.r_varrer, {}), (tabs, '_rodar_regras', tabs.r_regras, {})]:
            with patch.object(alvo, fn, quebra):
                rota(None, q)
                self.espera()
            self.assertEqual((tabs.JOB['rodando'], tabs.JOB['erro']), (False, 'ValueError: broke'))
        with patch.object(measurements, '_perguntar', quebra):
            with self.assertRaises(ValueError):
                measurements.a_perfil(None, {'dominio': 'datas'})
        self.assertEqual(pv.ocupado(), '')
        with patch.object(tabs, '_reaplicar', quebra), patch.object(tabs, '_answer_edit_aplicar', quebra):          # the final reapply fails too
            tabs.answer_edit_r_ligar(None, {'id': 'todas', 'ligada': 0})
            self.espera()
        self.assertEqual(tabs.JOB['erro'], 'ValueError: broke | while reapplying: broke')
        with patch.dict(measurements.TAREFAS, medir=quebra):
            measurements.a_iniciar(None, {'tarefa': 'medir'})
            self.espera()
        self.assertEqual((measurements.JOB['rodando'], measurements.JOB['erro']), (False, 'ValueError: broke'))

    def test_exige_original_devolve_a_reserva(self):
        self.s.marcar('blk.0.ssm_out.weight', 'manual')
        self.recusa(lambda: measurements.a_desligar(None, {'alvos': [[0, 1]], 'perguntas': ['x'], 'semente': 1}), 'not equal to the champion')
        self.recusa(lambda: measurements.a_pular(None, {'camadas': [0], 'n': 2}), 'not equal to the champion')
        self.assertEqual(pv.ocupado(), '')
        self.assertIn('blk.0.ssm_out.weight', self.s.est['editados'])              # the owner's edit stays as it was

    def test_editor_recusa_durante_trabalho_e_volta(self):
        por = {'t': 'blk.0.ssm_out.weight', 'linha': 1, 'coluna': 1, 'valor': 5}
        srv.executa('por', por)
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        antes = bytes(self.s.mem.b)
        segue = self.segura(tabs.r_regras, {}, tabs, '_rodar_regras')
        for nome in sorted(srv.ESCREVE):
            q = dict(por, t='tudo') if nome == 'restaurar' else dict(por, itens=[{'linha': 0, 'vetor': [0] * 8}], nome='x', arquivo='x', forca=0)
            self.recusa(lambda: srv.executa(nome, q), 'in use by Nomes (measuring with the rules) since ')
        self.recusa(lambda: srv.executa('conceito_forca', {'nome': 'c', 'forca': 0}), 'in use by Nomes')
        self.assertEqual(bytes(self.s.mem.b), antes)
        for nome, q in [('ler', {'t': T}), ('estado', {}), ('tensores', {}), ('estat', {'t': T}), ('diario', {}), ('imagem', {'t': T}), ('answer_edit_estado', {}), ('expert_pruning_estado', {}),
                        ('buscar', {'t': T, 'cond': 'maior', 'a': 1})]:
            srv.executa(nome, q)                                                     # reads are never blocked
        segue.set()
        self.espera()
        srv.executa('desfazer', {})
        self.assertTrue(self.s.igual())

    def test_recusado_nao_grava(self):
        self.poe(tabs.answer_edit_ARQ, {'trocas': [{'id': 't1', 'pergunta': 'p', 'original': 'o', 'nova': 'n', 'ligada': True, 'estados': []}], 'bateria': ['a'], 'base': {}, 'agora': {}, 'seq': 1})
        self.poe(tabs.steering_ARQ, {'areas': [], 'seq': 4})
        self.poe(tabs.persistent_edits_ARQ, {'ligada': True, 'itens': {'poda:leve': True}, 'carga': '1:0'})
        foto = lambda: {a: open(a, 'rb').read() for a in (tabs.answer_edit_ARQ, tabs.steering_ARQ, tabs.persistent_edits_ARQ)} | {'prova': os.path.exists(tabs.validation_ARQ)}
        antes = foto()
        segue = self.segura(tabs.state_map_r_medir, {'pergunta': 'p2'}, tabs, '_mapear')
        for fn in [lambda: tabs.answer_edit_r_ligar(None, {'id': 't1', 'ligada': 0}), lambda: tabs.answer_edit_r_apagar(None, {'id': 't1'}), lambda: tabs.r_bateria(None, {'texto': 'b'}),
                   lambda: tabs.steering_r_criar(None, dict(nome='n', dentro='d', fora='f', alvo='t05', perguntas=list('abcd'))), lambda: tabs.steering_r_apagar(None, {'id': 'x'}),
                   lambda: tabs.r_julgar(None, {'chave': 'troca:t1', 'meta': 50}), lambda: tabs.r_agora(None, {})]:
            self.recusa(fn, 'in use by Mapa')
        with patch.object(pv, 'achar_processo', lambda: (1, 'm', '9')), patch.object(tabs, '_pronto', lambda: True):
            tabs._olha()                                                          # new load in the middle of a job: waits its turn, without marking the load as seen
            self.assertEqual(foto(), antes)
            segue.set()
            self.espera()
            tabs._olha()
            self.espera()
        self.assertEqual(self.le(tabs.persistent_edits_ARQ)['carga'], '1:9')
        self.assertEqual(self.le(tabs.persistent_edits_ARQ)['ultima']['itens'][0]['ok'], True)
        self.assertEqual(tabs._ligado(tabs._expert_pruning_carrega()), 'leve')

    def test_ensaio_segura_e_solta(self):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        q = {'nome': 'c', 'forca': 0.5, 'segundos': 60}
        srv.executa('conceito_ensaio', q)
        self.assertFalse(self.s.igual())
        self.recusa(lambda: srv.executa('conceito_ensaio', q), 'Editor (trial of concept c)')
        self.recusa(lambda: srv.executa('conceito_bancada', dict(q, p_assunto='a', p_controle='b')), 'Editor (trial of concept c)')
        self.recusa(lambda: tabs.expert_pruning_r_ligar(None, {'id': 'leve', 'ligada': 1}), 'Editor (trial of concept c)')
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio()
        self.assertEqual((pv.ocupado(), self.s.igual(), self.s.est['editados']), ('', True, {}))
        srv.executa('por', {'t': T, 'linha': 1, 'coluna': 1, 'valor': 1})
        self.recusa(lambda: srv.executa('conceito_ensaio', q), 'differs from disk')
        self.assertEqual(pv.ocupado(), '')
        srv.executa('conceito_bancada', dict(q, p_assunto='a', p_controle='b'))
        self.assertEqual(pv.ocupado(), '')

    def test_corrida(self):
        """20 requests at the same time: one gets in, the others are refused."""
        segue, feitos, recusas = threading.Event(), [], []

        def tenta():
            try:
                pv.iniciar({'erro': ''}, lambda: segue.wait(10), 'X')
                feitos.append(1)
            except SystemExit as e:
                recusas.append(e.msg)
        ts = [threading.Thread(target=tenta) for _ in range(20)]
        [t.start() for t in ts], [t.join() for t in ts]
        segue.set()
        self.assertEqual((len(feitos), len(recusas)), (1, 19))

class Passo2(teste_unificacao_Base):
    H = np.array([1., -.5, .3, .8, -.2, .6, .1, -.9])

    def troca_pronta(self, *alvos):
        os.makedirs(tabs.answer_edit_PASTA + '/estados', exist_ok=True)
        ts = []
        for i, a in enumerate(alvos):
            np.save(tabs._estado_arq(f't{i}_0'), np.roll(self.H, i))
            ts.append({'id': f't{i}', 'pergunta': f'p{i}', 'original': 'o', 'nova': 'n', 'ligada': False, 'estados': [{'id': f't{i}_0', 'pos': 0, 'alvo': a, 'ref': 1, 'erro': 0}]})
        self.poe(tabs.answer_edit_ARQ, {'trocas': ts, 'bateria': [], 'base': {'T:' + t['id']: 'o' for t in ts}, 'agora': {}, 'seq': len(ts)})

    def area_pronta(self, *toks):
        for i, _ in enumerate(toks):
            np.save(f'{tabs.steering_PASTA}/ar{i}_a.npy', self.H)
        self.poe(tabs.steering_ARQ, {'areas': [{'id': f'ar{i}', 'nome': f'area {i}', 'tok': t, 'beta': 2.0, 'pronta': True, 'ligada': False} for i, t in enumerate(toks)], 'seq': len(toks)})

    def liga(self, i, on=1):
        tabs.answer_edit_r_ligar(None, {'id': f't{i}', 'ligada': on})
        self.espera()

    def dono(self, nome=T):
        return pv.livro(self.s).get(nome, {})

    def mudou(self, *linhas):
        """Only these rows of output.weight differ from disk."""
        d = self.s.tensores[T]
        fora = [i for i in range(VOC) if not np.array_equal(self.s.linha(i), pv.ler_disco(d, i * DIM, DIM))]
        self.assertEqual(fora, sorted(linhas))

    def por(self, linha, valor=5, t=T):
        return srv.executa('por', {'t': t, 'linha': linha, 'coluna': 2, 'valor': valor})

    def test_contas(self):
        p = _mod('posse')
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
        antes = open(tabs.answer_edit_ARQ, 'rb').read(), bytes(self.s.mem.b)
        self.recusa(lambda: tabs.answer_edit_r_ligar(None, {'id': 't0', 'ligada': 1}), 'edited by Editor', 'restore that part in the Weight editor')
        self.assertEqual((open(tabs.answer_edit_ARQ, 'rb').read(), bytes(self.s.mem.b), pv.ocupado(), tabs.JOB['rodando']), (*antes, '', False))
        self.por(6)
        srv.executa('desfazer', {})
        srv.executa('desfazer', {})
        self.liga(0)
        self.mudou(5)

    def test_areas(self):
        self.troca_pronta(5)
        self.area_pronta(5, 7)
        tabs.steering_r_ligar(None, {'id': 'ar0', 'ligada': 1})
        tabs.steering_r_ligar(None, {'id': 'ar1', 'ligada': 1})
        self.assertEqual(self.dono(), {'Áreas': [[5, 6], [7, 8]]})
        self.recusa(lambda: tabs.answer_edit_r_ligar(None, {'id': 't0', 'ligada': 1}), 'edited by Áreas', 'turn off the area in the Areas tab')
        self.assertFalse(self.le(tabs.answer_edit_ARQ)['trocas'][0]['ligada'])
        tabs.steering_r_ligar(None, {'id': 'ar0', 'ligada': 0})
        self.mudou(7)
        self.por(30)
        tabs.steering_r_ligar(None, {'id': 'ar1', 'ligada': 0})
        self.mudou(30)
        self.recusa(lambda: self.por(5) and tabs.steering_r_ligar(None, {'id': 'ar0', 'ligada': 1}), 'edited by Editor')
        self.assertFalse(self.le(tabs.steering_ARQ)['areas'][0]['ligada'])

    def test_mapa_preserva_as_outras(self):
        """The map really measures (borrowed probes) with an area on and an edit by the owner: only the map's rows go back."""
        self.area_pronta(7)
        tabs.steering_r_ligar(None, {'id': 'ar0', 'ligada': 1})
        self.por(20)
        foto, donos = bytes(self.s.mem.b), json.loads(json.dumps(self.dono()))
        vazios = []
        self.s.mem.ao_gravar = lambda *a: vazios.append(T not in self.s.est['editados'])
        tabs.state_map_r_medir(None, {'pergunta': 'qualquer coisa'})
        self.espera()
        self.assertEqual(tabs.JOB['erro'], '')
        self.assertFalse(any(vazios))                                               # 'editados' never empties midway: the model's port does not reopen
        self.assertEqual((bytes(self.s.mem.b), self.dono()), (foto, donos))
        h = np.load(glob.glob(tabs.answer_edit_PASTA + '/estados/b_*.npy')[0])
        self.assertLess(np.abs(h - _h('qualquer coisa', 0)).max(), 0.05)             # and the state reading is still right
        self.por(SONDAS[3][0], .01)                                                      # probe taken by the owner: refuses and leaves it as is
        foto = bytes(self.s.mem.b)
        tabs.state_map_r_medir(None, {'pergunta': 'outra coisa'})
        self.espera()
        self.assertIn('edited by Editor', tabs.JOB['erro'])
        self.assertEqual(bytes(self.s.mem.b), foto)

    def test_troca_criar_inteiro(self):
        self.por(20)
        tabs.answer_edit_r_criar(None, {'pergunta': 'quem', 'nova': 't05'})
        self.espera()
        self.assertEqual(tabs.JOB['erro'], '')
        t = self.le(tabs.answer_edit_ARQ)['trocas'][0]
        self.assertTrue(self.pedir('quem', 1)[0] == 't05' and t['ligada'])
        self.assertEqual(set(self.dono()), {'Troca', 'Editor'})
        com = tabs.r_perguntar(None, {'texto': 'quem'})
        self.assertTrue(com['mudou'] and com['com'].startswith('t05'))
        self.assertTrue(tabs.answer_edit_r_estado(None, {})['trocas'][0]['ligada'])
        srv.executa('restaurar', {'t': T})                                          # restored from outside: the tab learns it is no longer on
        self.assertFalse(tabs.answer_edit_r_estado(None, {})['trocas'][0]['ligada'])

    def poda(self, on):
        tabs.expert_pruning_r_ligar(None, {'id': 'leve', 'ligada': on})
        self.espera()

    def test_receita_nao_desfaz_poda(self):
        self.poda(1)
        self.assertEqual((tabs.expert_pruning_r_estado(None, {})['ligado'], self.dono(PODADA)), ('leve', {'Poda': [[0, 12]]}))
        for on in (1, 0):
            foto = bytes(self.s.mem.b)
            if on:
                self.assertEqual(self.recusa(lambda: tabs.presets_r_ligar(None, {'id': 'calma', 'ligada': 1})),
                                 f'Part {PODADA} is already edited by Poda. First, turn off the pruning in the Neural pruning tab.')
            else:
                tabs.presets_r_ligar(None, {'id': 'calma', 'ligada': 0})
            self.assertEqual(bytes(self.s.mem.b), foto)
        self.poda(0)
        self.assertTrue(self.s.igual())
        tabs.presets_r_ligar(None, {'id': 'calma', 'ligada': 1})
        self.assertTrue(tabs._ligada('calma'))
        self.recusa(lambda: self.por(1, t=PODADA), 'edited by Receitas', 'turn off the recipe in the Recipes tab')
        self.poda(1)
        self.assertIn('There are other edited weights', tabs.JOB['erro'])
        tabs.presets_r_ligar(None, {'id': 'calma', 'ligada': 0})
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
        self.assertTrue(self.s.igual() and not pv.livro(self.s))

    def test_injecao_mostra_a_recusa_no_item(self):
        self.poe(tabs.persistent_edits_ARQ, {'ligada': True, 'itens': {'receita:calma': True, 'poda:leve': True}, 'carga': '1:0'})
        tabs.r_agora(None, {})
        self.espera()
        it = self.le(tabs.persistent_edits_ARQ)['ultima']['itens']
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


class Passo3(teste_unificacao_Base):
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
            self.assertEqual(pv.corrigir(r, g, tipo), _corrigir_base(r, g, tipo), (r, g, tipo))
            n += pv.corrigir(r, g, tipo)['acerto']
        self.assertTrue(500 < n < 3500)                                             # the set has right and wrong answers
        self.assertIs(measurements.corrigir, pv.corrigir)

    def test_mcnemar_igual_aos_dois(self):
        for p in range(40):
            for g in range(40):
                self.assertEqual(pv.mcnemar(p, g), _mcnemar_base(p, g))
                self.assertEqual(pv.mcnemar(p, g, unilateral=True), _mcnemar_entorno(g, p))
        for f in ('mcnemar', 'holm', 'intervalo', 'ALFA'):
            self.assertIs(getattr(_mod('regras'), f), getattr(_mod('correcao'), f))
        self.assertEqual(measurements.VERSAO, 2)

    def test_ordem_dos_argumentos_nos_chamadores(self):
        """8 gains and 1 loss must give a small p everywhere (swapping the order would give nearly 1)."""
        orig = [('RESPOSTA: 1', 0, 0.)] * 8 + [('RESPOSTA: 1', 1, 0.)]
        novo = [('RESPOSTA: 1', 1, 0.)] * 8 + [('RESPOSTA: 1', 0, 0.)]
        self.assertEqual(measurements.pareado(orig, novo)['p'], round(10 / 512, 4))
        self.poe(measurements.PASTA + '/caderno.json', [{'id': 'm1', 'quando': 'x', 'ferramenta': 'posto', 'dados': {'tensor': 't', 'ganhou': 8, 'perdeu': 1, 'de': 9, 'original': 1, 'editado': 8}}])
        measurements._semear()
        self.assertEqual(self.le(measurements.PASTA + '/ensaios.json')[0]['p'], round(10 / 512, 4))
        with patch.object(measurements, '_expandir', lambda e: e), patch.object(measurements, 'aplicar', lambda e: ([], 1)), patch.object(measurements, 'voltar_ao_campeao', lambda n=None: []), \
                patch.object(measurements, '_medir', lambda l: {'aritmetica': [('', 1)] * 8 + [('', 0)]}), patch.object(measurements, '_base', lambda d, n: {'aritmetica': {'acertos': [0] * 8 + [1], 'respostas': [''] * 9}}), \
                patch.object(measurements, '_perguntar', lambda *a: ''), patch.object(measurements, 'ensaio', lambda t, a, c, *r: (None, c)):
            r = measurements.j_triagem({'edicoes': [{}], 'dominios': ['aritmetica'], 'n': 9})
        self.assertEqual((r['por_dominio']['aritmetica']['p_mcnemar'], r['previsao']['p']), (round(10 / 512, 4),) * 2)

    def test_entorno_usa_o_corretor_unico(self):
        self.assertEqual([measurements.confere(r, '42', 'int') for r in ('42', 'RESPOSTA: 42', 'RESPOSTA: 42 reais', '', None)], [1, 1, 0, 0, 0])
        it = {'p': '', 'g': '42', 't': 'int'}
        self.assertEqual(measurements.acerto('conta\nRESPOSTA: 42', it), 0)
        self.poe(measurements.PASTA + '/regua.json', {'modo': 'raciocinio'})
        self.assertEqual([measurements.acerto(r, it) for r in ('conta 40+2\nRESPOSTA: 42', '**RESPOSTA: 42**', 'sem linha 42', '42')], [1, 1, 0, 0])

    def test_todo_gabarito_e_aceito(self):
        """The right answer, in the requested format, scores 1 in every generator (including those of the sealed set) and level."""
        for d in [*measurements.GERADORES, 'humano']:
            for nv in measurements.NIVEIS:
                for it in measurements.itens(d, nv, 'vis', 1, 12):
                    self.assertEqual(measurements.confere('RESPOSTA: ' + it['g'].split('|')[0], it['g'], it['t']), 1, (d, it))
        for f in measurements.LACRADAS:
            for nv in measurements.NIVEIS:
                for it in measurements._itens_lacrados(f, nv, 'lacrado', 1, 12):
                    self.assertEqual(measurements.confere('RESPOSTA: ' + it['g'], it['g'], it['t']), 1, (f, it))

    def test_nota_nao_depende_da_ordem_dos_sinonimos(self):
        """Expected answer with synonyms: the right answer scores the same wherever it is in the list; in a wrong one the most likely synonym counts."""
        lp, ini = math.log, [('RESPOSTA', -.01, []), (':', -.01, []), (' ', -.01, [])]
        certa = ini + [('perene', lp(.95), [('perene', lp(.95)), ('eterno', lp(.02))]), ('<|im_end|>', lp(.9), [])]
        errada = ini + [('breve', lp(.95), [('breve', lp(.95)), ('eterno', lp(.02)), ('perene', lp(.01))]), ('<|im_end|>', lp(.9), [])]
        for g in ('duradouro|eterno|permanente|perene', 'perene|duradouro|eterno|permanente'):
            self.assertAlmostEqual(measurements.nota(certa, g, 'texto'), lp(.95))
            self.assertAlmostEqual(measurements.nota(errada, g, 'texto'), lp(.02))
        self.assertEqual(measurements.nota(certa, '|', 'texto'), measurements.PISO)

    def test_nota_de_resposta_vazia_e_o_piso(self):
        """"RESPOSTA:" and then the end token: it did not answer. The marker is not read as text, and the score does not depend on the chance of stopping."""
        ini = [('RESPOSTA', -.01, []), (':', -.01, [])]
        for fim in ('<|im_end|>', '</s>', '<|endoftext|>'):
            for lp in (-.1, -6.):
                for meio in ([], [('\n', -.5, [])]):
                    toks = ini + meio + [(fim, lp, [(fim, lp), ('perene', -6.), ('imend', -3.)])]
                    for g, t in (('perene', 'texto'), ('imend|s', 'texto'), ('42', 'int')):
                        self.assertEqual(measurements.nota(toks, g, t), measurements.PISO, (fim, lp, meio, g))
        parou = ini + [(' per', -.2, []), ('<|im_end|>', -.3, [('<|im_end|>', -.3), ('ene', -2.)])]     # began right and stopped: the chance of going on counts
        self.assertAlmostEqual(measurements.nota(parou, 'perene', 'texto'), -2.2)

    def test_confianca_nao_conta_o_token_de_fim(self):
        """The confidence is the lowest probability among the tokens of the value: the doubt about stopping (end token) is left out, the one about the value is not."""
        v = [('RESPOSTA', .99, []), (':', .99, []), (' ', .99, []), ('42', .96, [])]
        for fim in ([], [('<|im_end|>', .05, [])], [('</s>', .05, [])], [('\n', .9, []), ('<|im_end|>', .05, [])]):
            self.assertEqual(measurements._escore('RESPOSTA: 42', v + fim), .96, fim)
        self.assertEqual(measurements._escore(' RESPOSTA: 42', v + [('<|im_end|>', .05, [])]), .96)       # text not aligned with the tokens
        self.assertEqual(measurements._escore('RESPOSTA: 4 2', v[:3] + [('4', .96, []), (' ', .9, []), ('2', .3, []), ('<|im_end|>', .05, [])]), .3)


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
        return [i for a, b in pv.diferentes(self.s, nome, pv._tudo(self.s, nome)) for i in range(a, b)]

    # ------------------------------------------------ A. trial

    def ensaio(self, seg):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        real = threading.Timer
        with patch.object(srv.threading, 'Timer', lambda s, f, a=(): real(seg, f, a)):
            srv.executa('conceito_ensaio', {'nome': 'c', 'forca': 0.5, 'segundos': 60})

    def test_ensaio_temporizador_de_verdade_com_medida_e_restaurar_no_meio(self):
        self.ensaio(.6)
        self.assertEqual(pv.livro(self.s)['blk.0.ffn_down_exps.weight'], {'Editor': [[3, 6]]})
        with patch.object(measurements, '_perguntar', lambda *a, **k: 'RESPOSTA: 1'), patch.object(measurements, '_versao', lambda: ('p', 'm')), patch.object(srv, '_uso', lambda t: np.ones((2, 3))):
            measurements.a_perfil(None, {'dominio': 'datas', 'n': 2})
            measurements.a_variantes(None, {'dominio': 'datas', 'n': 2})
            measurements.a_atlas(None, {'modo': 'comparar', 'texto_a': 'a', 'texto_b': 'b'})
        self.por(20)
        srv.executa('desfazer', {})
        srv.executa('conceito_forca', {'nome': 'c', 'forca': 2})
        srv.executa('restaurar', {'t': 'tudo'})
        self.assertTrue(self.s.igual())
        self.recusa(lambda: tabs.expert_pruning_r_ligar(None, {'id': 'leve', 'ligada': 1}), 'Editor (trial of concept c)')
        self.recusa(lambda: measurements.a_desligar(None, {'alvos': [[0, 1]], 'perguntas': ['x'], 'semente': 1}), 'Editor (trial of concept c)')
        self.por(20)
        self.espera()                                                               # the timer fires on its own
        self.assertEqual((srv.ENSAIO['info'], os.path.exists(srv.ENSAIO_ARQ)), (None, False))
        self.mudou(20)                                                              # and does not touch what the owner edited meanwhile
        self.assertEqual(set(self.s.est['editados']), {T})
        linhas = [json.loads(x)['evento'] for x in open(srv.DIARIO, encoding='utf-8')]
        self.assertEqual(linhas.count('trial restored'), 1)

    def test_medida_que_passa_do_fim_do_ensaio_herda_a_reserva(self):
        self.ensaio(60)
        measurements._reserva('capability profile')
        self.recusa(lambda: measurements._reserva('error signal'), 'Conhecer (capability profile)')
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio()
        self.recusa(lambda: tabs.expert_pruning_r_ligar(None, {}), 'Conhecer (capability profile)')
        measurements.OCUPADO.release()
        self.assertEqual(pv.ocupado(), '')

    def test_fim_de_um_ensaio_nao_solta_o_outro(self):
        self.ensaio(60)
        velha = srv.ENSAIO['ficha']
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio(velha)
        self.ensaio(60)
        nova = srv.ENSAIO['ficha']
        srv._fim_ensaio(velha)                                                      # arrived late
        self.assertIs(pv.DONO, nova)
        self.assertTrue(srv.ENSAIO['info'] and os.path.exists(srv.ENSAIO_ARQ) and not self.s.igual())
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio(nova)
        self.assertTrue(self.s.igual() and pv.DONO is None)

    def test_ensaio_que_falha_ao_armar_solta(self):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        for alvo in ('_forca', '_diario'):
            with patch.object(srv, alvo, side_effect=ValueError('x')), self.assertRaises(ValueError):
                srv.executa('conceito_ensaio', {'nome': 'c', 'forca': 0.5, 'segundos': 60})
            self.assertEqual((pv.ocupado(), srv.ENSAIO['info']), ('', None))

    # ------------------------------------------------ B. grader

    def test_base_antiga_contra_corretor_novo(self):
        its = measurements.itens('aritmetica', 3, 'vis', 1, 4)
        resp = [f'RESPOSTA: {its[0]["g"]}', f'**RESPOSTA: {its[1]["g"]}**', its[2]['g'], 'RESPOSTA: x']
        self.poe(measurements.PASTA + '/base.json', {'aritmetica': {'nivel': 3, 'respostas': resp, 'acertos': [1, 1, 0, 0], 'quando': 'x'}})
        with patch.object(measurements, '_perguntar', side_effect=AssertionError('must not ask the model')):
            b = measurements._base(['aritmetica'], 4)
        self.assertEqual(b['aritmetica']['acertos'], [1, 0, 1, 0])
        self.assertEqual(self.le(measurements.PASTA + '/base.json')['aritmetica'], {'nivel': 3, 'respostas': resp, 'acertos': [1, 0, 1, 0], 'quando': 'x', 'corretor': 2})
        with patch.object(measurements, '_grava', side_effect=AssertionError('already up to date')):
            measurements._base(['aritmetica'], 4)

    def test_versao_do_corretor_nos_arquivos(self):
        with patch.object(measurements, '_versao', lambda: ('p', 'm')):
            measurements.registrar('x', 'f', {})
        self.poe(measurements.PASTA + '/ensaios.json', [])
        measurements.ensaio('x', {}, {'de': 1, 'original': 0, 'editado': 1, 'ganhou': 1, 'perdeu': 0, 'p': .5}, {'chance': 50}, 1, 1, None)
        with patch.object(measurements, '_agent_sandbox_responder', lambda l: [('', 0)] * len(l)):
            measurements.j_calibrar({'n': 1})
        for arq, onde in (('caderno', 0), ('ensaios', 0), ('regua', None)):
            d = self.le(f'{measurements.PASTA}/{arq}.json')
            self.assertEqual((d if onde is None else d[onde])['corretor'], 2, arq)

    # ------------------------------------------------ ownership

    def test_achados_em_milhares_de_linhas_com_trocas_ligadas(self):
        self.usa(voc=9000)
        self.poe(tabs.answer_edit_PASTA + '/sondas.json', [(i, f'x{i}') for i in range(8900, 8917)])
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
        self.assertEqual(tabs.JOB['erro'], '')
        self.liga(0)
        self.liga(1, 0)
        self.liga(0, 0)
        self.assertEqual((tabs.JOB['erro'], self.fora()), ('', linhas.tolist()))
        self.assertLess(time.time() - t0, 5)
        srv.executa('desfazer', {})
        self.assertTrue(self.s.igual())

    def test_estado_antigo_com_mais_de_uma_mao(self):
        self.troca_pronta(5, 9)
        self.liga(0)
        self.por(20)
        del self.s.est['posse']                                                     # as it was before installing; the last note is from the Editor
        self.assertTrue(tabs.answer_edit_r_estado(None, {})['trocas'][0]['ligada'])
        self.assertEqual(self.dono(), {'Troca': [[5, 6]], 'Editor': [[20, 21]]})
        del self.s.est['posse']
        tabs.state_map_r_medir(None, {'pergunta': 'qualquer coisa'})
        self.espera()
        self.assertEqual((tabs.JOB['erro'], self.dono()), ('', {'Troca': [[5, 6]], 'Editor': [[20, 21]]}))
        self.mudou(5, 20)
        del self.s.est['posse']
        self.liga(0, 0)
        self.mudou(20)
        self.area_pronta(7)
        srv.executa('restaurar', {'t': 'tudo'})
        self.por(20)
        tabs.steering_r_ligar(None, {'id': 'ar0', 'ligada': 1})                             # now the last note is from the area
        del self.s.est['posse']
        self.assertEqual(self.dono(), {'Áreas': [[7, 8]], 'Editor': [[20, 21]]})
        tabs.steering_r_ligar(None, {'id': 'ar0', 'ligada': 0})
        self.mudou(20)

    def quantizado(self, tipo, dim):
        s = self.usa(tipo=tipo, dim=dim, voc=40)
        disco = bytes(s.mem.b)
        self.assertEqual(self.fora(), [])
        for aba, ls in (('Troca', [3, 4, 30]), ('Editor', [6, 12])):
            pv.tomar(s, aba, T, pv.trechos(ls))
            self.suja(T, *ls[:-1])                                                  # the last one of each stays equal to disk
            s.marcar(T, 'x')
        self.assertEqual(self.fora(), [3, 4, 6])
        pv.aparar(s, 'Editor', T)
        self.assertEqual(self.dono(), {'Troca': [[3, 5], [30, 31]], 'Editor': [[6, 7]]})
        lb = s.tensores[T]['bytes'] // 40
        self.assertEqual(srv._fora_dos_outros(s, T, 0, s.tensores[T]['bytes'], self.dono()), [[0, 3 * lb], [5 * lb, 30 * lb], [31 * lb, 40 * lb]])
        with srv.Operacao(s, 'op', {'t': T}):                                       # Editor operation on row 8, keeping the whole tensor for undo
            pv.tomar(s, 'Editor', T, [[8, 9]])
            srv._gancho(s.ende[T], s.tensores[T]['bytes'])
            self.suja(T, 8)
            s.marcar(T, 'y')
        self.assertEqual(self.fora(), [3, 4, 6, 8])
        pv.devolver(s, 'Troca', T, so=[[3, 4]])                                  # the swap changes after the operation
        srv.executa('desfazer', {})
        self.assertEqual((self.fora(), self.dono()), ([4, 6], {'Troca': [[4, 5], [30, 31]], 'Editor': [[6, 7]]}))      # row 3 does not come back
        pv.devolver(s, 'Troca', T)
        pv.devolver(s, 'Editor', T)
        self.assertEqual((bytes(s.mem.b), s.est['editados'], self.dono()), (disco, {}, {}))

    def test_quantizado_q8_0(self):
        self.quantizado('Q8_0', 64)

    def test_quantizado_q4_k(self):
        self.quantizado('Q4_K', 512)

    def test_linha_que_nao_fecha_em_bloco(self):
        """The part is only taken and given back whole: ownership is never dropped without restoring."""
        s = self.usa(tipo='Q4_K', dim=100, voc=40)
        disco = bytes(s.mem.b)
        pv.tomar(s, 'Troca', T, [[3, 4]])
        s.mem.b[9] ^= 1
        s.marcar(T, 'x')
        self.assertEqual(self.dono(), {'Troca': [[0, 40]]})
        self.recusa(lambda: pv.exigir(s, 'Editor', T, [[30, 31]]), 'edited by Troca')
        pv.devolver(s, 'Troca', T, so=[[3, 4]])
        self.assertTrue(self.dono() and bytes(s.mem.b) != disco)
        pv.devolver(s, 'Troca', T)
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
            tabs.state_map_r_medir(None, {'pergunta': 'qualquer coisa'})
            self.espera()
            self.assertEqual(tabs.JOB['erro'], '')
            self.recusa(lambda: tabs.answer_edit_r_ligar(None, {'id': 't1', 'ligada': 1}), 'row 20', 'edited by Editor')
            self.liga(0, 0)
            self.mudou(20, 21)
            tabs.steering_r_ligar(None, {'id': 'ar0', 'ligada': 1})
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
            with patch.object(pv, 'aparar', wraps=pv.aparar) as m:
                srv._contribuicao(self.s, lista[:3], 1, 'c')
        self.assertEqual(m.call_count, 1)
        self.assertEqual(self.dono('blk.0.ffn_down_exps.weight'), {'Editor': [[9, 24]]})

    # ------------------------------------------------ reservation

    def test_atlas_sem_thread_solta(self):
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError('no thread')), patch.object(measurements, '_atlas', lambda: None), self.assertRaises(RuntimeError):
            measurements.a_atlas(None, {'modo': 'construir'})
        self.assertEqual((measurements.ATLAS['rodando'], pv.ocupado()), (False, ''))

    def test_retomadas_esperam_a_reserva_sem_gastar_tentativa(self):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        with srv.TRAVA:
            srv._contribuicao(self.s, [[0, 1]], .5, 'c')
        self.suja('blk.0.ssm_out.weight', 2)
        self.s.marcar('blk.0.ssm_out.weight', 'entorno: x')
        self.poe(srv.ENSAIO_ARQ, {'nome': 'c'})
        self.poe(measurements.PASTA + '/andamento.json', {'tensores': ['blk.0.ssm_out.weight']})
        ficha, real, voltas = pv.pegar('Nomes', 'measuring'), time.sleep, []

        def dorme(s):
            voltas.append(s)
            real(.0005)
        with patch.object(pv.time, 'sleep', dorme):
            ts = [threading.Thread(target=f, daemon=True) for f in (measurements.ao_iniciar, sandbox._retomar)]
            [t.start() for t in ts]
            while len(voltas) < 400:                                                # far more than the 60 attempts
                real(.001)
            self.assertTrue(all(t.is_alive() for t in ts) and not self.s.igual())
            pv.soltar(ficha)
            [t.join(10) for t in ts]
        self.assertTrue(self.s.igual() and not os.path.exists(srv.ENSAIO_ARQ) and not os.path.exists(measurements.PASTA + '/andamento.json'))
        self.assertEqual(pv.ocupado(), '')
        n = []
        with patch.object(pv.time, 'sleep', lambda s: None):
            pv.insistir('X', '', lambda: n.append(1) or 1 / 0)
        self.assertEqual((len(n), pv.ocupado()), (60, ''))                    # real failures still have a limit

    def test_script_de_fora_segura_a_reserva(self):
        import subprocess
        p = subprocess.Popen(['sleep', '60'])
        self.addCleanup(p.kill)
        srv.executa('reserva', {'pid': p.pid, 'quem': 'Script', 'oque': 'measuring the concepts'})
        self.recusa(lambda: tabs.expert_pruning_r_ligar(None, {'id': 'leve', 'ligada': 1}), 'Script (measuring the concepts)')
        self.recusa(lambda: measurements._reserva('profile'), 'Script')
        orig = [float(x) for x in self.s.linha(3)]
        for v in ([1.] * DIM, orig):                                                # borrows and gives back, as an outside measuring script does
            srv.executa('linha_vetor', {'t': T, 'itens': [{'linha': 3, 'vetor': v, 'modo': 'fixar'}]})
        srv.executa('restaurar', {'t': T})
        srv.executa('reserva', {'pid': p.pid, 'soltar': 1})
        self.assertEqual((pv.ocupado(), self.s.igual()), ('', True))
        srv.executa('reserva', {'pid': p.pid, 'quem': 'Script'})
        p.kill()
        p.wait()
        self.assertEqual(pv.ocupado(), '')                                    # a dead script holds nothing
        pv.soltar(pv.pegar('Nomes'))


class Ligar(unittest.TestCase):
    def test_todos_os_modulos(self):
        mods = [_mod('agent_sandbox'), _mod('conhecer'), _mod('caminho'), _mod('medida'), _mod('grader'), sandbox, _mod('answer_edit'), _mod('state_map'), _mod('tensor_names'), _mod('steering'), _mod('validation'), _mod('presets'), _mod('outlier_scan'), _mod('expert_pruning'), _mod('persistent_edits')]
        with tempfile.TemporaryDirectory() as p, patch.object(threading.Thread, 'start', lambda self: None), patch.object(pv.Memoria, 'gravar', pv.Memoria.gravar), \
                patch.object(sandbox, 'CHAVE_ARQ', p + '/chave'), patch.object(sandbox, 'REG', p + '/reg'), patch.object(measurements, 'PASTA', p + '/agent_sandbox'):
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


# ===== teste_partial_load (was teste_carga.py) =====
"""Tests of the Partial load tab. No model, no GPU and no network: /proc is a fake folder, the engine memory is a plain file,
the GGUF has a few MB and the fake engine is a thread that obeys `layers` and `trace`."""

PID = 4321
STATUS = '''target 48
applied 48
min 42
max 48
error
layer 42 vram 1657071488 ram 0
layer 43 vram 1651343360 ram 0
layer 44 vram 1657071488 ram 0
layer 45 vram 1657071488 ram 0
layer 46 vram 1919215488 ram 0
layer 47 vram 1913487360 ram 0
'''
CAM = {int(l.split()[1]): int(l.split()[3]) for l in STATUS.splitlines() if l.startswith('layer')}


def faz_gguf(arq, tensores):
    """tensores: {nome: (dims, tipo, bytes)}"""
    tx = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
    cab, pos = b'GGUF' + struct.pack('<IQQ', 3, len(tensores), 1) + tx('general.name') + struct.pack('<I', 8) + tx('teste'), 0
    for n, (dims, tipo, b) in tensores.items():
        cab += tx(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', pv.NUM_TIPO[tipo], pos)
        pos += -(-len(b) // 32) * 32
    with open(arq, 'wb') as f:
        f.write(cab + bytes(-len(cab) % 32))
        for _, _, b in tensores.values():
            f.write(b + bytes(-len(b) % 32))


def modelo(camadas=4):
    rng, t = np.random.default_rng(5), {'token_embd.weight': ([256, 9000], 'Q4_K'), 'per_layer_token_embd.weight': ([256, 20000], 'Q4_K'), 'output_norm.weight': ([256], 'F32')}
    for c in range(camadas):
        t.update({f'blk.{c}.attn_gate.weight': ([256, 5000], 'Q8_0'), f'blk.{c}.ffn_down_exps.weight': ([256, 64, 128], 'Q4_K'), f'blk.{c}.attn_norm.weight': ([256], 'F32')})
    return {n: (d, q, rng.integers(1, 256, int(np.prod(d)) // pv.LEITURA[q][0] * pv.LEITURA[q][1], np.uint8).tobytes()) for n, (d, q) in t.items()}


class Motor(threading.Thread):
    """Obeys the control folder as gufo does: one layer at a time, status replaced in one go."""
    def __init__(self, pasta, usado=None, cheia_em=None):
        super().__init__(daemon=True)
        self.pasta, self.usado, self.alvo, self.tem, self.grava, self.reg, self.vivo, self.cheia_em, self.erro = pasta, usado, 48, 48, False, 0, True, cheia_em, ''
        self.escreve()

    def escreve(self):
        if self.usado:                                                  # before the status: whoever sees the layer moved already reads the right VRAM
            with open(self.usado + '.tmp', 'w') as f:
                f.write(str((60 << 30) + sum(b for c, b in CAM.items() if c < self.tem)))
            os.replace(self.usado + '.tmp', self.usado)
        l = [f'target {self.alvo}', f'applied {self.tem}', 'min 42', 'max 48', f'error {self.erro}'] + [f'layer {c} vram {b if c < self.tem else 0} ram {0 if c < self.tem else b}' for c, b in CAM.items()]
        l += [f'trace {"on" if self.grava else "off"}', f'trace_records {self.reg}', f'trace_bytes {self.reg * 40}']
        with open(self.pasta + '/status.tmp', 'w') as f:
            f.write('\n'.join(l) + '\n')
        os.replace(self.pasta + '/status.tmp', self.pasta + '/status')

    def run(self):
        le = lambda n: open(self.pasta + '/' + n).read().strip() if os.path.exists(self.pasta + '/' + n) else ''
        while self.vivo:
            try:
                alvo, tr = le('layers'), le('trace')
                if alvo:
                    self.alvo = int(alvo)
                if self.alvo != self.tem:
                    if self.alvo > self.tem and self.tem == self.cheia_em:
                        self.erro = 'not enough free VRAM'
                    else:
                        self.tem += 1 if self.alvo > self.tem else -1
                        self.erro = ''
                if tr:
                    novo = tr == '1'
                    if novo and not self.grava:
                        self.reg = 0
                        for n in ('', '.passes'):
                            open(self.pasta + '/trace.bin' + n, 'wb').close()
                    self.grava = novo
                if self.grava:
                    self.reg += 7
                    with open(self.pasta + '/trace.bin', 'ab') as f:
                        f.write(b'x' * 280)
                self.escreve()
            except (OSError, ValueError):
                pass
            time.sleep(.03)


class teste_partial_load_Sessao(pv.Sessao):
    """An engine that loaded the file `caminho` (as it sees it). On the GPU: the raw ones; the rest it converted or reads from the file."""
    def __init__(self, raiz, caminho, estado, mem, converte=('attn_gate',), so_arquivo=('per_layer_token_embd.weight',), inicio='1'):
        self.pid, self.modelo, self.inicio, self.motor, self.porta = PID, caminho, inicio, 'gufo', 8091
        self.tensores, self.ende, pos = pv.ler_gguf(f'{raiz}{caminho}'), {}, 4096
        self.arq_estado = estado
        est = json.load(open(estado)) if os.path.exists(estado) else {}
        novo = est.get('inicio') != inicio
        if novo:
            with open(mem, 'wb') as m:
                for n, t in self.tensores.items():
                    vazio = pv.amostra_disco(t, 0, 32) == tabs.marca(n)
                    if t['bytes'] < 1 << 20 or n in so_arquivo or (not vazio and any(c in n for c in converte)):
                        continue
                    self.ende[n] = pos
                    m.seek(pos)
                    m.write(pv.amostra_disco(t, 0, t['bytes']))
                    pos += t['bytes'] + 4096
            est = {'inicio': inicio, 'modelo': caminho, 'editados': {}, 'ende': self.ende}
        self.mem = pv.Memoria.__new__(pv.Memoria)
        self.mem.fd = os.open(mem, os.O_RDWR)
        self.est, self.ende = est, est['ende']
        self.salvar()

    def __del__(self):
        with contextlib.suppress(OSError, AttributeError):
            os.close(self.mem.fd)


def nasce(p, inicio):
    with open(f'{p}/proc/{PID}/stat', 'w') as f:
        f.write(f'{PID} (gufo) S ' + '0 ' * 18 + inicio + ' 0\n')


def monta(p, modelo_bytes=None):
    """Fake machine in folder p: returns (proc, drm, path of the whole model)."""
    raiz = f'{p}/proc/{PID}/root'
    for d in (raiz + '/controle', f'{p}/proc/self', f'{p}/drm/card0/device', f'{p}/drm/card1/device', p + '/real', p + '/partial_load'):
        os.makedirs(d)
    faz_gguf(p + '/real/m.gguf', modelo_bytes or modelo())
    os.symlink(p + '/real', raiz + '/modelos')                          # in the container the folder has another name
    põe = lambda a, t: open(a, 'w').write(t)
    põe(f'{p}/proc/meminfo', 'MemTotal: 32000000 kB\nMemFree: 1 kB\nMemAvailable: 21000000 kB\n')
    põe(f'{p}/proc/{PID}/mountinfo', f'10 1 0:9 / / rw - overlay o rw\n11 10 8:1 {p}/real /modelos ro - ext4 /dev/x rw\n12 10 8:1 {p}/esq /esq ro - ext4 /dev/x rw\n')
    põe(f'{p}/proc/self/mountinfo', '1 0 8:1 / / rw - ext4 /dev/x rw\n')
    nasce(p, '1')
    põe(f'{p}/proc/{PID}/environ', 'A=1\0GUFO_RESIDENCY_DIR=/controle\0B=2\0')
    põe(raiz + '/controle/status', STATUS)
    for c, tot, us in (('card0', 1 << 30, 5), ('card1', 96 << 30, 70 << 30)):
        põe(f'{p}/drm/{c}/device/mem_info_vram_total', str(tot))
        põe(f'{p}/drm/{c}/device/mem_info_vram_used', str(us))


class teste_partial_load_Base(unittest.TestCase):
    def setUp(self):
        self.p = p = tempfile.mkdtemp(dir=os.environ.get('CARGA_TMP'))
        self.addCleanup(shutil.rmtree, p, True)
        self.bytes = modelo()
        monta(p, self.bytes)
        self.raiz, self.ctl = f'{p}/proc/{PID}/root', f'{p}/proc/{PID}/root/controle'
        self.s = teste_partial_load_Sessao(self.raiz, '/modelos/m.gguf', p + '/estado.json', p + '/mem')
        self.diario = []
        for x in (patch.object(tabs, 'PROC', p + '/proc'), patch.object(tabs, 'DRM', p + '/drm'), patch.object(tabs, 'partial_load_PASTA', p + '/partial_load'),
                  patch.object(tabs, 'partial_load_SRV', srv), patch.object(srv, 'sessao', lambda: self.s), patch.object(srv, '_diario', lambda **k: self.diario.append(k)),
                  patch.object(pv, 'fim', self.fim)):
            x.start()
            self.addCleanup(x.stop)
        pv.DONO = None
        srv.HIST.clear()
        tabs.ULTIMA.clear()
        tabs.RESULTADO.clear()
        for j in (tabs.JOB, tabs.JOB_CRIAR, tabs.JOB_ANALISE):
            j.update(rodando=False, passo='', pct=0, erro='', fim='')

    @staticmethod
    def fim(msg):
        e = SystemExit(1)
        e.msg = msg
        raise e

    def recusa(self, fn, trecho):
        with self.assertRaises(SystemExit) as c:
            fn()
        self.assertIn(trecho, c.exception.msg)

    def motor(self, **k):
        m = Motor(self.ctl, **{'usado': self.p + '/drm/card1/device/mem_info_vram_used', **k})
        m.start()
        self.addCleanup(m.join, 60)
        self.addCleanup(setattr, m, 'vivo', False)
        return m

    def ate(self, pronto):
        """Waits for it to happen, not for a time: the 2 minutes only keep a broken test from hanging."""
        fim = time.monotonic() + 120
        while not pronto():
            self.assertLess(time.monotonic(), fim)
            time.sleep(.01)

    def espera(self, job=tabs.JOB, erro=''):
        self.ate(lambda: not job['rodando'])
        self.assertIn(erro, job['erro']) if erro else self.assertEqual(job['erro'], '')
        self.assertEqual(pv.ocupado(), '')


class Camadas(teste_partial_load_Base):
    def test_le_o_status(self):
        d = tabs.partial_load_r_estado(None, {})
        self.assertEqual([d['controle'][k] for k in ('target', 'applied', 'min', 'max', 'error')], [48, 48, 42, 48, ''])
        self.assertEqual(d['controle']['camadas'][4], [46, 1919215488, 0])
        self.assertEqual((d['vram'], d['ram']), ([70 << 30, 96 << 30], [21000000 << 10, 32000000 << 10]))      # the large card, not the first one
        self.assertEqual((d['motor'], d['real'], d['interruptor']), ('m.gguf', self.p + '/real/m.gguf', None))
        json.dumps(d)

    def test_sem_controle_e_sem_motor(self):
        open(f'{self.p}/proc/{PID}/environ', 'w').write('A=1\0')
        d = tabs.partial_load_r_estado(None, {})
        self.assertEqual((d['controle'], d['pasta']), (None, False))
        self.recusa(lambda: tabs.partial_load_r_camadas(None, {'camadas': 44}), 'does not have memory control')
        with patch.object(srv, 'sessao', lambda: pv.fim('No engine')):
            d = tabs.partial_load_r_estado(None, {})
        self.assertEqual((d['motor'], d['erro']), (None, 'No engine'))

    def test_aplica(self):
        self.motor()
        for ruim in (41, 49, 'x', None):
            self.recusa(lambda: tabs.partial_load_r_camadas(None, {'camadas': ruim}), 'Invalid' if ruim in ('x', None) else 'between 42 and 48')
        tabs.partial_load_r_camadas(None, {'camadas': 44})
        self.espera()
        u = tabs.partial_load_r_estado(None, {})['ultima']
        self.assertEqual((u['de'], u['para'], u['vram']), (48, 44, -sum(CAM[c] for c in (44, 45, 46, 47))))
        self.assertGreater(u['seg'], 0)

    def test_motor_recusa(self):
        m = self.motor(cheia_em=45)
        tabs.partial_load_r_camadas(None, {'camadas': 43})
        self.espera()
        tabs.partial_load_r_camadas(None, {'camadas': 48})
        self.espera(erro='not enough free VRAM')
        self.assertEqual(m.tem, 45)

    def test_reserva_ocupada(self):
        self.motor()
        f = pv.pegar('Nomes', 'measuring')
        try:
            for fn in (lambda: tabs.partial_load_r_camadas(None, {'camadas': 44}), lambda: tabs.partial_load_r_medir(None, {})):
                with patch.object(tabs, '_partial_load_api', lambda s: ''):
                    self.recusa(fn, f"The weights are in use by Nomes (measuring) since {f['hora']}.")
        finally:
            pv.soltar(f)

    def test_interruptor(self):
        self.recusa(lambda: tabs.r_motor(None, {'ligar': 1}), 'motor.json')
        tabs._partial_load_salva(self.p + '/partial_load/motor.json', {'ligar': ['touch', self.p + '/ligou'], 'desligar': ['sh', '-c', 'echo broke >&2; exit 3'], 'aviso': 'restarts'})
        self.assertEqual(tabs.partial_load_r_estado(None, {})['interruptor'], {'aviso': 'restarts', 'ligado': True})
        tabs.r_motor(None, {'ligar': 1})
        self.espera()
        self.assertTrue(os.path.exists(self.p + '/ligou'))
        tabs.r_motor(None, {'ligar': 0})
        self.espera(erro='broke')

    def test_medidas(self):
        textos = iter(['some text', 'some text', 'other'])
        with patch.object(tabs, '_partial_load_api', lambda s: ''), patch.object(tabs, '_gera', lambda api: (time.sleep(.002), next(textos), 200, 54.1)[1:]):
            for _ in range(3):
                tabs.partial_load_r_medir(None, {})
                self.espera()
        m = tabs.partial_load_r_estado(None, {})['medidas']
        self.assertEqual([x['igual'] for x in m], [None, True, False])
        self.assertEqual((m[0]['camadas'], m[0]['toks'], m[0]['vram']), (48, 54.1, 70 << 30))
        tabs.r_medidas_apagar(None, {'id': m[0]['id']})
        tabs.r_medidas_apagar(None, {'id': m[1]['id']})
        self.assertEqual([x['igual'] for x in tabs._medidas()], [None])              # the reference becomes the first one left
        tabs.r_medidas_apagar(None, {'tudo': 1})
        self.assertEqual(tabs._medidas(), [])

    def test_geracao(self):
        """The request and the reading of the answer, against a fake server on the port the engine declares."""
        from http.server import BaseHTTPRequestHandler, HTTPServer
        pedidos = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def fala(self, d):
                b = json.dumps(d).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self.fala({'data': [{'id': 'x'}]})

            def do_POST(self):
                pedidos.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.fala(dict({'choices': [{'message': {'content': 'oi'}}], 'usage': {'completion_tokens': 200}}, **({'timings': {'predicted_per_second': 49.04}} if len(pedidos) == 1 else {})))
        h = HTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=h.serve_forever, daemon=True).start()
        self.addCleanup(h.server_close)
        self.addCleanup(h.shutdown)
        self.s.porta = h.server_port
        api = tabs._partial_load_api(self.s)
        self.assertEqual(tabs._gera(api), ('oi', 200, 49.0))
        with patch.object(tabs, 'time', type('R', (), {'time': iter([10., 10.5]).__next__})):
            self.assertEqual(tabs._gera(api)[2], 400)  # no timings: tokens over the clock
        self.assertEqual((pedidos[0]['temperature'], pedidos[0]['seed'], pedidos[0]['max_tokens']), (0, 7, 200))


class Especialistas(teste_partial_load_Base):
    def test_grava_guarda_apaga(self):
        self.recusa(lambda: tabs.r_guardar(None, {'nome': 'x'}), 'There is no recording')
        m = self.motor()
        tabs.r_gravar(None, {'ligar': 1})
        d = tabs.partial_load_r_estado(None, {})
        self.assertEqual(d['controle']['trace'], 'on')
        self.assertGreater(d['controle']['trace_records'], 0)
        self.recusa(lambda: tabs.r_guardar(None, {'nome': ' / '}), 'Give it a name')
        self.assertEqual(tabs.r_guardar(None, {'nome': '../meu uso'})['nome'], 'meu_uso')
        r = self.p + '/partial_load/rastros/'
        self.assertEqual((os.path.getsize(r + 'meu_uso.bin'), os.path.exists(r + 'meu_uso.bin.passes'), tabs._arquivos_traco(self.ctl)), (os.path.getsize(r + 'meu_uso.bin'), True, []))
        self.assertEqual((m.grava, m.reg * 40), (False, os.path.getsize(r + 'meu_uso.bin')))            # saving stopped the recording on its own
        info = tabs._le(r + 'meu_uso.info.json')
        self.assertEqual(info['expert_bytes'], 256 * 64 // 256 * 144)
        tabs.r_gravar(None, {'ligar': 1})
        tabs.r_gravar(None, {'ligar': 0})
        self.assertEqual(tabs.r_guardar(None, {'nome': 'meu uso'})['nome'], 'meu_uso-2')     # does not overwrite
        tabs.r_rastro_apagar(None, {'nome': 'meu_uso'})
        self.assertEqual([x['nome'] for x in tabs._lista_rastros()], ['meu_uso-2'])
        self.assertEqual(sorted(os.listdir(r)), ['meu_uso-2.bin', 'meu_uso-2.bin.passes', 'meu_uso-2.info.json'])

    def test_motor_sem_gravacao(self):
        with patch.object(tabs.time, 'time', iter(range(0, 1000, 4)).__next__):
            self.recusa(lambda: tabs.r_gravar(None, {'ligar': 1}), 'may not have that feature')

    def test_analise(self):
        os.makedirs(self.p + '/partial_load/rastros')
        arq = self.p + '/partial_load/rastros/uso.bin'
        rastro_sintetico(arq)
        tabs._partial_load_salva(arq[:-4] + '.info.json', {'expert_bytes': 1000})
        self.recusa(lambda: tabs.r_rastro(None, {'nome': 'uso'}), 'has not been analyzed yet')
        self.recusa(lambda: tabs.r_analisar(None, {'nome': 'nada'}), 'not found')
        self.recusa(lambda: tabs.r_analisar(None, {'nome': 'uso', 'tamanhos': '32 abc'}), 'Invalid')
        self.recusa(lambda: tabs.r_analisar(None, {'nome': 'uso', 'tamanhos': '0'}), 'must be positive')
        f = pv.pegar('Nomes')                                                   # analysis is only math: it runs while the weights are busy
        segue, analisar = threading.Event(), tabs._analisar
        try:
            with patch.object(tabs, '_analisar', lambda *a: (segue.wait(120), analisar(*a))):
                tabs.r_analisar(None, {'nome': 'uso', 'tamanhos': '4, 8', 'ms': '0.5'})
                self.recusa(lambda: tabs.r_analisar(None, {'nome': 'uso'}), 'already running')
                segue.set()
                self.ate(lambda: not tabs.JOB_ANALISE['rodando'])
        finally:
            pv.soltar(f)
        self.assertEqual(tabs.JOB_ANALISE['erro'], '')
        d = tabs.r_rastro(None, {'nome': 'uso'})
        self.assertEqual(d['pedido']['cache_sizes'], [4, 8])
        for k in ('tokens', 'requests', 'layers', 'experts', 'top_k', 'concentration', 'cache', 'measured', 'estimated'):
            self.assertIn(k, d['dados'])
        self.assertEqual((d['dados']['layers'], d['dados']['experts'], d['dados']['top_k'], d['dados']['expert_bytes']), (2, 32, 4, 1000))
        self.assertEqual([c['experts_per_layer'] for c in d['dados']['cache']], [4, 8])
        self.assertIn('read_ms_per_token', d['dados']['cache'][0]['rules']['lru'])


    def test_nome_repetido_e_longo(self):
        os.makedirs(self.p + '/partial_load/rastros')
        for n in ('a' * 60, 'b' * 59):
            vistos = []
            for _ in range(11):
                nome = tabs._livre_nome(tabs._nome(n))
                open(f'{self.p}/partial_load/rastros/{nome}.bin', 'w').write(nome)
                vistos.append(nome)
            self.assertEqual(len(set(vistos)), 11)
            for nome in vistos:                                                        # the name comes back unchanged through the UI
                self.assertEqual(open(tabs._rastro({'nome': nome})).read(), nome)

    def test_guardar_nao_perde_a_origem(self):
        self.motor()
        tabs.r_gravar(None, {'ligar': 1})
        tabs.r_gravar(None, {'ligar': '0'})                                           # from the address bar: '0' means no
        fontes = tabs._arquivos_traco(self.ctl)
        with patch.object(tabs.os, 'statvfs', lambda x: type('V', (), {'f_bavail': 0, 'f_frsize': 1})()):
            self.recusa(lambda: tabs.r_guardar(None, {'nome': 'x'}), 'Not enough disk space')
        with patch.object(tabs.shutil, 'copyfile', side_effect=OSError(5, 'disk error')), self.assertRaises(OSError):
            tabs.r_guardar(None, {'nome': 'x'})
        self.assertEqual((tabs._arquivos_traco(self.ctl), os.listdir(self.p + '/partial_load/rastros')), (fontes, []))
        tabs.r_guardar(None, {'descartar': 1})
        self.assertEqual(tabs._arquivos_traco(self.ctl), [])

    def test_rotulos_de_cada_gravacao(self):
        self.motor()
        for nome, rot in (('um', {'0': 'math'}), ('dois', None)):
            rastro_sintetico(self.ctl + '/trace.bin')
            if rot:
                tabs._partial_load_salva(self.ctl + '/labels.json', rot)
            tabs.r_guardar(None, {'nome': nome})
            self.assertFalse(os.path.exists(self.ctl + '/labels.json'))
            tabs.r_analisar(None, {'nome': nome, 'tamanhos': '8'})
            self.espera(tabs.JOB_ANALISE)
            self.assertEqual(tabs.JOB_ANALISE['nome'], nome)
            d = tabs.r_rastro(None, {'nome': nome})['dados']
            self.assertEqual((d['labelled'], list(d['groups'])), (bool(rot), ['math'] if rot else ['request 0']))
        tabs.r_rastro_apagar(None, {'nome': 'um'})
        self.assertFalse([x for x in os.listdir(self.p + '/partial_load/rastros') if x.startswith('um')])

    def test_interruptor_guarda_a_gravacao(self):
        m = self.motor()
        tabs._partial_load_salva(self.p + '/partial_load/motor.json', {'ligar': ['true'], 'desligar': ['false']})
        tabs.r_gravar(None, {'ligar': 1})
        tabs.r_motor(None, {'ligar': '0'})
        self.espera(erro='failed')
        self.assertEqual((m.grava, open(self.ctl + '/trace').read().strip(), [x['nome'][:18] for x in tabs._lista_rastros()]), (False, '0', ['saved_at_desligar_']))
        self.assertIn('was saved as saved_at_desligar_', tabs.RESULTADO['texto'])
        self.assertIn('desligar', self.diario[-1]['evento'])
        self.diario.clear()
        f = pv.pegar('Nomes')
        self.recusa(lambda: tabs.r_motor(None, {'ligar': 1}), 'in use by Nomes')
        pv.soltar(f)
        self.assertEqual(self.diario, [])                                              # a refusal does not go to the log

    def test_so_rastro_e_parada_sozinha(self):
        """GUFO_RESIDENCY_MOVABLE=0: min equal to max and no layer line at all."""
        open(self.ctl + '/status', 'w').write('target 48\napplied 48\nmin 48\nmax 48\nerror \ntrace off\ntrace_records 9\ntrace_bytes 360\n')
        open(self.ctl + '/trace', 'w').write('1\n')
        d = tabs.partial_load_r_estado(None, {})
        self.assertEqual((d['controle']['camadas'], d['controle']['min'], d['parou_sozinha'], d['cegas'], d.get('erro')), ([], 48, True, 0, None))

    def test_disco_de_esqueleto(self):
        """The skeleton file is all holes: the read that is measured must be the one of the real model."""
        e = Esqueleto('test_cria')
        e.__dict__.update(p=self.p, raiz=self.raiz, ctl=self.ctl, bytes=self.bytes, s=self.s)
        with patch.object(srv, 'sessao', lambda: e.s):
            e.cria()
            e.sobe()
            with patch.object(tabs, 'measure_disk', lambda a, n: (self.assertEqual(a, os.path.realpath(self.p + '/real/m.gguf')), 1.25)[1]):
                self.assertEqual(tabs.r_disco(None, {})['ms'], 1.25)


class CamadasFalhas(teste_partial_load_Base):
    def test_erro_antigo_nao_conta_e_o_novo_volta_o_pedido(self):
        m = self.motor(cheia_em=45)
        m.erro_fixo = True
        with patch.object(Motor, 'escreve', autospec=True, side_effect=ESCREVE_COM_AVISO):
            self.ate(lambda: 'expert trace' in tabs.partial_load_r_estado(None, {})['controle']['error'])
            tabs.partial_load_r_camadas(None, {'camadas': 44})
            self.espera()
        tabs.partial_load_r_camadas(None, {'camadas': 48})
        self.espera(erro='not enough free VRAM')
        self.assertEqual(open(self.ctl + '/layers').read().strip(), '45')              # the engine does not keep trying afterwards

    def test_relogio_zera_a_cada_camada(self):
        """Six layers at 100 s each: slow, but it moves, and it is not treated as a silent engine."""
        agora, passos = [0.], iter([47, 46, 45, 44, 43, 42])
        st = lambda n: {'target': 42, 'applied': n, 'min': 42, 'max': 48, 'error': '', 'camadas': []}
        atual = [48]

        def dorme(_):
            agora[0] += 50
            if agora[0] % 100 == 0:
                atual[0] = next(passos, 42)
        with patch.object(tabs, '_status', lambda p: st(atual[0])), patch.object(tabs.time, 'sleep', dorme), patch.object(tabs.time, 'time', lambda: agora[0]):
            tabs._partial_load_aplicar(PID, '1', self.ctl, 42)
        self.assertEqual(tabs.ULTIMA['para'], 42)

    def test_motor_morre_no_meio(self):
        os.remove(f'{self.p}/proc/{PID}/stat')
        t0 = time.monotonic()
        tabs.partial_load_r_camadas(None, {'camadas': 44})
        self.espera(erro='went down')
        self.assertLess(time.monotonic() - t0, 60)                                   # well before the 2 minutes of a silent engine

    def test_status_pela_metade(self):
        for t in ('', 'target 48\napp', 'target 48\napplied 48\nmin 42\nmax 48\nlayer 42 vram', 'target x\napplied 1\nmin 1\nmax 1\n'):
            open(self.ctl + '/status', 'w').write(t)
            d = tabs.partial_load_r_estado(None, {})
            self.assertEqual((d['controle'], d.get('erro'), d['motor']), (None, None, 'm.gguf'))

    def test_sem_placa(self):
        shutil.rmtree(self.p + '/drm')
        self.motor(usado=None)
        tabs.partial_load_r_camadas(None, {'camadas': 44})
        self.espera()
        self.assertIsNone(tabs.partial_load_r_estado(None, {})['ultima']['vram'])

    def test_medir_so_o_motor_escolhido(self):
        import socket
        with socket.socket() as k:
            k.bind(('127.0.0.1', 0))
            self.s.porta = k.getsockname()[1]
            with patch.object(tabs, '_gera', side_effect=AssertionError):
                self.recusa(lambda: tabs.partial_load_r_medir(None, {}), f'did not answer on port {self.s.porta}')
        livre = []
        with patch.object(tabs.urllib.request, 'urlopen', side_effect=lambda *a, **k: livre.append(not srv.TRAVA.locked()) or (_ for _ in ()).throw(OSError())):
            self.recusa(lambda: tabs.partial_load_r_medir(None, {}), 'did not answer')
        self.assertEqual(livre, [True])

    def test_medida_marca_mudanca_e_compara_por_modelo(self):
        m = self.motor()

        def gera(api):
            m.pasta and open(self.ctl + '/layers', 'w').write('47')
            self.ate(lambda: tabs._status(self.ctl)['applied'] == 47)
            return 'x', 200, 50.
        with patch.object(tabs, '_partial_load_api', lambda s: ''), patch.object(tabs, '_gera', gera):
            tabs.partial_load_r_medir(None, {})
            self.espera()
        x = tabs._medidas()[0]
        self.assertEqual((x['mudou'], x['camadas'], x['arquivo']), (True, 47, os.path.realpath(self.p + '/real/m.gguf')))
        tabs._partial_load_salva(self.p + '/partial_load/medidas.json', [{'id': str(i), 'arquivo': a, 'sha': h} for i, (a, h) in enumerate((('A', 1), ('B', 2), ('A', 1), ('B', 1)))])
        self.assertEqual([x['igual'] for x in tabs._medidas()], [None, None, True, False])

    def test_camada_movel_fora_de_vista(self):
        open(self.ctl + '/status', 'w').write('target 4\napplied 4\nmin 3\nmax 4\nerror \nlayer 3 vram 9 ram 0\n')
        self.assertEqual(tabs.partial_load_r_estado(None, {})['cegas'], 0)
        del self.s.ende['blk.3.ffn_down_exps.weight']
        self.assertEqual(tabs.partial_load_r_estado(None, {})['cegas'], 1)


def ESCREVE_COM_AVISO(self):
    with open(self.pasta + '/status.tmp', 'w') as f:
        f.write(f'target {self.alvo}\napplied {self.tem}\nmin 42\nmax 48\nerror {self.erro or "cannot start the expert trace"}\ntrace off\n')
    os.replace(self.pasta + '/status.tmp', self.pasta + '/status')


def rastro_sintetico(arq, L=2, E=32, K=4, passes=40, linhas=3):
    """GUFOXTRC v2 + .passes, as the engine writes it (the format expert_usage.py reads)."""
    rng = np.random.default_rng(1)
    b = b'GUFOXTRC' + struct.pack('<I', 2) + b'S' + struct.pack('<4I', L, E, K, 3) + bytes(48) + bytes(struct.calcsize('<dIdIdII')) + struct.pack('<I', 0)
    for il in range(L):
        b += bytes(12) + struct.pack('<3Q', 400, 300, 300)
    b += struct.pack('<I', 0) + bytes(L * E * 16)
    with open(arq, 'wb') as f, open(arq + '.passes', 'w') as g:
        f.write(b)
        for i in range(passes):
            g.write(f'p {i} 1 {"prompt" if i == 0 else "decode"} {i * linhas} {linhas} {int(i == 0)}\n')
            for il in range(L):
                ids = np.stack([np.minimum(rng.geometric(.2, 60) - 1, E - 1) for _ in range(linhas)])
                ids = np.stack([np.concatenate([np.unique(x), np.arange(E)])[:K] for x in ids]).astype('<i4')
                f.write(b'P' + bytes(24) + struct.pack('<2I', il, linhas) + bytes(24) + ids.tobytes() + bytes(linhas * K))


class Esqueleto(teste_partial_load_Base):
    def cria(self, reais=None):
        c = tabs.r_convertidos(None, {'limite_mb': 1}) if reais is None else None
        r = tabs.partial_load_r_criar(None, {'real': self.p + '/real/m.gguf', 'pasta': self.p + '/esq', 'limite_mb': 1, 'reais': reais if c is None else '\n'.join(c['reais'])})
        self.espera(tabs.JOB_CRIAR)
        return c, r

    def sobe(self, inicio='2'):
        """The engine becomes one that loaded the skeleton, which it sees at /esq."""
        nasce(self.p, inicio)
        alvo = self.raiz + '/esq'
        if not os.path.exists(alvo):
            os.symlink(self.p + '/esq', alvo)
        self.s = teste_partial_load_Sessao(self.raiz, '/esq/m.gguf', self.p + '/estado.json', self.p + '/mem', inicio=inicio)
        tabs.ajustar(self.s)
        return self.s

    def na_gpu(self, n):
        return self.s.mem.ler(self.s.ende[n], self.s.tensores[n]['bytes'])

    def test_cria(self):
        c, r = self.cria()
        self.assertEqual((c['reais'], c['arquivo']), ([f'blk.{i}.attn_gate.weight' for i in range(4)], ['per_layer_token_embd.weight']))
        a, b, m = self.p + '/real/m.gguf', self.p + '/esq/m.gguf', tabs._le(self.p + '/esq/m.esqueleto.json')
        t, e = pv.ler_gguf(a), pv.ler_gguf(b)
        self.assertEqual(os.path.getsize(a), os.path.getsize(b))
        self.assertEqual([(n, x['pos'], x['bytes'], x['tipo']) for n, x in t.items()], [(n, x['pos'], x['bytes'], x['tipo']) for n, x in e.items()])
        self.assertEqual(set(m['vazios']), {'token_embd.weight', 'per_layer_token_embd.weight', *(f'blk.{i}.ffn_down_exps.weight' for i in range(4))})
        for n in t:
            x = pv.amostra_disco(e[n], 0, e[n]['bytes'])
            self.assertEqual(x, tabs.marca(n) + bytes(len(x) - 32) if n in m['vazios'] else self.bytes[n][2], n)
        disco = os.stat(b).st_blocks * 512
        self.assertLess(disco, os.path.getsize(a) - sum(m['vazios'].values()) + 8192 * (len(m['vazios']) + 4))    # really sparse
        self.assertLessEqual(disco, r['mb'] * 2**20 + 65536)
        self.assertEqual((m['real'], m['versao'], m['reais']), ([a], tabs.VERSAO, c['reais']))

    def test_recusas_ao_criar(self):
        q = {'real': self.p + '/real/m.gguf', 'pasta': self.p + '/esq', 'limite_mb': 1}
        for muda, frase in (({'real': '/nao/existe.gguf'}, 'not found'), ({'pasta': 'x'}, 'full path'), ({'pasta': self.p + '/real'}, 'of the real model itself'),
                            ({'reais': 'blk.99.x'}, 'Does not exist in this model: blk.99.x'), ({'limite_mb': 0.00001}, 'must be positive'), ({'limite_mb': 9999}, 'No tensor')):
            self.recusa(lambda: tabs.partial_load_r_criar(None, dict(q, **muda)), frase)
        v = os.statvfs(self.p)
        with patch.object(tabs.os, 'statvfs', lambda x: type('V', (), {'f_bavail': 10, 'f_frsize': v.f_frsize})()):
            self.recusa(lambda: tabs.partial_load_r_criar(None, q), 'Not enough disk space')
        self.assertFalse(os.path.exists(self.p + '/esq'))

    def test_convertidos_com_camada_movel(self):
        """A layer that can go to RAM and does not show up on the GPU does not count as converted, except for a type that is converted in all of them."""
        open(self.ctl + '/status', 'w').write('target 4\napplied 3\nmin 3\nmax 4\nerror \nlayer 3 vram 0 ram 9\n')
        del self.s.ende['blk.3.ffn_down_exps.weight']
        self.assertEqual(tabs.r_convertidos(None, {})['reais'], [f'blk.{i}.attn_gate.weight' for i in range(4)])

    def test_puxa_e_esvazia(self):
        self.recusa(lambda: tabs.r_puxar(None, {'tudo': 1}), 'did not load a skeleton')
        self.cria()
        s = self.sobe()
        d = tabs.partial_load_r_estado(None, {})['esqueleto']
        self.assertEqual((d['cheias'], d['total'], d['camadas'], d['convertidos'], d['verdade'], d['verdade_n']), (0, 6, 4, 0, {'attn_gate': [0, 1, 2, 3]}, [4, 5]))
        self.assertEqual(d['tipos'], {'ffn_down_exps': {i: False for i in range(4)}})
        self.recusa(lambda: tabs.r_puxar(None, {}), 'Say what')
        self.recusa(lambda: tabs.r_puxar(None, {'de': 7}), 'No part')
        self.assertEqual((tabs.r_esvaziar(None, {'tudo': 1})['pecas'], tabs.JOB['rodando']), (0, False))
        tabs.r_puxar(None, {'de': '1', 'ate': '2'})
        self.espera()
        for i in range(4):
            n = f'blk.{i}.ffn_down_exps.weight'
            self.assertEqual(self.na_gpu(n), self.bytes[n][2] if i in (1, 2) else tabs.marca(n) + bytes(s.tensores[n]['bytes'] - 32))
        self.assertEqual((s.est['editados'], pv.difere(s, 'blk.1.ffn_down_exps.weight')), ({}, 0))      # the original of a pulled part is the real GGUF
        # panel restarted: same engine, new session, the state comes from the per-process file
        s = self.sobe()
        d = tabs.partial_load_r_estado(None, {})['esqueleto']
        self.assertEqual((d['tipos']['ffn_down_exps'], pv.difere(s, 'blk.2.ffn_down_exps.weight')), ({0: False, 1: True, 2: True, 3: False}, 0))
        tabs.r_esvaziar(None, {'tipo': 'ffn_down_exps', 'de': 2})
        self.espera()
        self.assertEqual(self.na_gpu('blk.2.ffn_down_exps.weight')[:32], tabs.marca('blk.2.ffn_down_exps.weight'))
        self.assertFalse(any(self.na_gpu('blk.2.ffn_down_exps.weight')[32:]))
        # everything, including the tensor that lives in the file
        antes = os.stat(self.p + '/esq/m.gguf').st_blocks
        tabs.r_puxar(None, {'tudo': 1})
        self.espera()
        e = pv.ler_gguf(self.p + '/esq/m.gguf')['per_layer_token_embd.weight']
        self.assertEqual(pv.amostra_disco(e, 0, e['bytes']), self.bytes['per_layer_token_embd.weight'][2])
        self.assertEqual(tabs.partial_load_r_estado(None, {})['esqueleto']['cheias'], 6)
        self.assertGreater(os.stat(self.p + '/esq/m.gguf').st_blocks, antes)
        self.assertIn('parts: ', tabs.RESULTADO['texto'])
        self.assertEqual(tabs.r_puxar(None, {'tudo': 1})['pecas'], 0)
        self.assertIn('already full', tabs.RESULTADO['texto'])
        # engine reloaded: what is on the GPU comes back empty; what lives in the file is still full
        self.sobe(inicio='3')
        d = tabs.partial_load_r_estado(None, {})['esqueleto']
        self.assertEqual((d['cheias'], [x[1] for x in d['soltos'] if not x[3]]), (1, [True]))
        tabs.r_esvaziar(None, {'tipo': 'per_layer_token_embd.weight'})
        self.espera()
        self.assertEqual(pv.amostra_disco(e, 0, 64), tabs.marca('per_layer_token_embd.weight') + bytes(32))
        self.assertLessEqual(os.stat(self.p + '/esq/m.gguf').st_blocks, antes + 16)      # the hole gives the space back

    def test_edicao_e_desfazer(self):
        self.cria()
        s, n = self.sobe(), 'blk.0.ffn_down_exps.weight'
        tabs.r_puxar(None, {'de': 0})
        self.espera()
        s.mem.gravar(s.ende[n] + 288, b'\1' * 144)
        pv.tomar(s, 'Editor', n)
        s.marcar(n, 'edicao')
        srv.HIST.append({'desc': 'x', 'partes': [(s.ende[n] + 288, b'\2' * 144)], 'bytes': 144, 'estourou': False, 'hora': '', 'posse': {}})
        srv.HIST.append({'desc': 'y', 'partes': [(s.ende['token_embd.weight'], b'\2')], 'bytes': 1, 'estourou': False, 'hora': '', 'posse': {}})
        self.assertEqual(tabs.partial_load_r_estado(None, {})['esqueleto']['editadas'], [[0, 'ffn_down_exps', 'Editor']])
        tabs.r_puxar(None, {'de': 0})                                                 # full, but edited: goes back to the real one
        self.espera()
        self.assertEqual((self.na_gpu(n), s.est['editados'], pv.livro(s)), (self.bytes[n][2], {}, {}))
        self.assertEqual([o['desc'] for o in srv.HIST], ['y'])
        s.mem.gravar(s.ende[n] + 288, b'\1' * 144)
        s.marcar(n, 'edicao')
        pv.posse_restaurar(s, n)                                                          # Restore in the Editor brings the weight back, not the empty part
        self.assertEqual(self.na_gpu(n), self.bytes[n][2])

    def test_falha_no_meio(self):
        self.cria()
        s, n = self.sobe(), 'token_embd.weight'
        velho = s.mem.gravar
        s.mem.gravar = lambda e, d: velho(e, d[:1000]) or pv.fim('crashed')
        tabs.r_puxar(None, {'tipo': n})
        self.espera(erro='crashed')
        self.assertEqual((self.na_gpu(n)[:32], n in s.est['editados'], tabs._cheios(s)[n]), (tabs.marca(n), True, False))
        s.mem.gravar = velho
        tabs.r_puxar(None, {'tipo': n})
        self.espera()
        self.assertEqual((self.na_gpu(n), s.est['editados']), (self.bytes[n][2], {}))

    def test_porta_fechada_do_comeco_ao_fim(self):
        """During the job there is always a part in 'editados': that is how the panel's window knows it cannot reopen."""
        self.cria()
        s, vistos = self.sobe(), []
        velho = s.mem.gravar
        s.mem.gravar = lambda e, d: vistos.append(len(s.est['editados'])) or velho(e, d)
        tabs.r_puxar(None, {'tudo': 1})
        self.espera()
        self.assertEqual((sorted(vistos), min(vistos) > 0, s.est['editados']), (vistos, True, {}))

    def test_reserva_e_motor_trocado(self):
        self.cria()
        s = self.sobe()
        f = pv.pegar('Poda', 'turning pruning on or off')
        for r in (tabs.r_puxar, tabs.r_esvaziar):
            self.recusa(lambda: r(None, {'tudo': 1}) if r is tabs.r_puxar else tabs._pedido({'tudo': 1}, True), f"The weights are in use by Poda (turning pruning on or off) since {f['hora']}.")
        pv.soltar(f)
        self.assertEqual(self.na_gpu('token_embd.weight')[:32], tabs.marca('token_embd.weight'))
        with self.assertRaises(SystemExit) as c:
            tabs._Trabalho(PID, 'outro', ['token_embd.weight'], True).roda()
        self.assertIn('changed in the middle', c.exception.msg)
        self.assertEqual(self.na_gpu('token_embd.weight')[:32], tabs.marca('token_embd.weight'))

    def test_sem_o_modelo_de_verdade(self):
        self.cria()
        self.sobe()
        tabs.r_puxar(None, {'de': 0})
        self.espera()
        os.rename(self.p + '/real', self.p + '/sumiu')
        s, n = self.sobe(), 'blk.0.ffn_down_exps.weight'                               # the panel still opens
        d = tabs.partial_load_r_estado(None, {})
        self.assertIn('Could not find the real model', d['erro_esqueleto'])
        for f in (pv.restaurar, pv.posse_restaurar):                                      # restoring fails before it writes
            with self.assertRaisesRegex(OSError, 'is not reachable'):
                f(s, n)
        self.assertEqual(self.na_gpu(n), self.bytes[n][2])
        self.recusa(lambda: tabs.r_puxar(None, {'tudo': 1}), 'Could not find the real model')
        os.rename(self.p + '/sumiu', self.p + '/real')
        self.assertEqual((tabs.partial_load_r_estado(None, {})['erro_esqueleto'], pv.difere(s, n)), ('', 0))       # it came back: works again, without a restart

    def test_destino_nunca_e_modelo_de_verdade(self):
        """A folder with another real model and the record of a skeleton of another name: nothing there may be replaced."""
        self.cria()
        faz_gguf(self.p + '/esq/outro.gguf', self.bytes)
        faz_gguf(self.p + '/real/outro.gguf', self.bytes)
        q = {'real': self.p + '/real/outro.gguf', 'pasta': self.p + '/esq'}
        self.recusa(lambda: tabs.partial_load_r_criar(None, q), 'is not a skeleton')
        os.remove(self.p + '/esq/outro.gguf')
        os.link(self.p + '/real/outro.gguf', self.p + '/esq/outro.gguf')               # the same file under another name
        self.recusa(lambda: tabs.partial_load_r_criar(None, q), 'of the real model itself')
        shutil.copyfile(self.p + '/real/m.gguf', self.p + '/esq/m.gguf')               # recorded, but someone put the whole model in its place
        self.recusa(lambda: tabs.partial_load_r_criar(None, dict(q, real=self.p + '/real/m.gguf')), 'is not a skeleton')
        os.symlink(self.p + '/real', self.p + '/atalho')
        self.recusa(lambda: tabs.partial_load_r_criar(None, dict(q, pasta=self.p + '/atalho')), 'of the real model itself')

    def test_dois_na_mesma_pasta_e_queda_no_meio(self):
        self.cria()
        um = open(self.p + '/esq/m.esqueleto.json').read()
        faz_gguf(self.p + '/real/n.gguf', self.bytes)
        q = {'real': self.p + '/real/n.gguf', 'pasta': self.p + '/esq'}
        troca_ = os.replace

        def cai(a, b):
            if b.endswith('n.gguf'):
                self.assertTrue(os.path.exists(self.p + '/esq/n.esqueleto.json'))      # the record is already there when the files go in
                raise OSError('crashed')
            troca_(a, b)
        with patch.object(tabs.os, 'replace', cai):
            tabs.partial_load_r_criar(None, q)
            self.espera(tabs.JOB_CRIAR, erro='crashed')
        self.assertEqual(sorted(os.listdir(self.p + '/esq')), ['m.esqueleto.json', 'm.gguf'])
        tabs.partial_load_r_criar(None, q)
        self.espera(tabs.JOB_CRIAR)
        self.assertEqual((sorted(os.listdir(self.p + '/esq')), open(self.p + '/esq/m.esqueleto.json').read()), (['m.esqueleto.json', 'm.gguf', 'n.esqueleto.json', 'n.gguf'], um))

    def test_esqueleto_nao_serve_de_modelo(self):
        self.cria()
        self.recusa(lambda: tabs.partial_load_r_criar(None, {'real': self.p + '/esq/m.gguf', 'pasta': self.p + '/esq2'}), 'is a skeleton, not the real model')

    def test_cabecalho_de_outro_tamanho(self):
        """The real GGUF gains a small tensor at the front after the skeleton is ready: the positions shift, and the original shifts along."""
        self.cria()
        s, n = self.sobe(), 'blk.1.ffn_down_exps.weight'
        faz_gguf(self.p + '/real/m.gguf', dict({'zz_novo_tensor_na_frente': ([256], 'F32', bytes(1024))}, **self.bytes))
        tabs.r_puxar(None, {'de': 1})
        self.espera()
        t = s.tensores[n]
        self.assertNotEqual(t['pos'], t['esq'][1])
        self.assertEqual((self.na_gpu(n), pv.difere(s, n)), (self.bytes[n][2], 0))
        s.mem.gravar(s.ende[n], bytes(64))
        s.marcar(n, 'edicao')
        pv.posse_restaurar(s, n)
        self.assertEqual(self.na_gpu(n), self.bytes[n][2])
        tabs.r_esvaziar(None, {'de': 1})
        self.espera()
        self.assertEqual(((t['arq'], t['pos']), pv.difere(s, n)), (t['esq'], 0))
        outro = dict(self.bytes)
        outro[n] = ([128, 128, 128], *outro[n][1:])                                    # same size in bytes, another shape
        faz_gguf(self.p + '/real/m.gguf', outro)
        self.sobe()
        self.recusa(lambda: tabs.r_puxar(None, {'tudo': 1}), 'does not match')

    def test_trava_por_pedaco(self):
        self.cria()
        s, presos, entrou, trava = self.sobe(), [], [], srv.TRAVA

        class Trava:
            locked = trava.locked
            visto = 0

            def __enter__(self):
                trava.acquire()

            def __exit__(self, *_):
                trava.release()
                if len(presos) > self.visto:                                          # released after writing a chunk: another request must get in now
                    self.visto = len(presos)
                    t = threading.Thread(target=lambda: entrou.append(tabs.partial_load_r_estado(None, {})['job']['rodando']), daemon=True)
                    t.start()
                    t.join(120)
        velho = s.mem.gravar
        s.mem.gravar = lambda e, d: presos.append((len(d), trava.locked())) or velho(e, d)
        with patch.object(tabs, 'PED', 100_000), patch.object(srv, 'TRAVA', Trava()):
            tabs.r_puxar(None, {'de': 0})
            self.espera()
        n = self.bytes['blk.0.ffn_down_exps.weight'][2]
        self.assertEqual((sum(x for x, _ in presos), len(presos), max(x for x, _ in presos), all(p for _, p in presos)), (len(n), -(-(len(n) - 32) // 100_000) + 1, 100_000, True))
        self.assertEqual(entrou, [True] * len(presos))                                 # another request gets in between one chunk and the next
        self.assertEqual((self.na_gpu('blk.0.ffn_down_exps.weight'), tabs.JOB['pct'] > 98), (n, True))

    def test_motor_trocado_no_meio_limpa_a_sessao_antiga(self):
        self.cria()
        s = self.sobe()
        outro = teste_partial_load_Sessao(self.raiz, '/modelos/m.gguf', self.p + '/outro.json', self.p + '/outra_mem', inicio='9')
        outro.pid = 77
        velho, vistas = s.mem.gravar, []

        def grava(e, d):
            velho(e, d)
            vistas.append(e)
            if len(vistas) == 3:                                                       # second part halfway through: the owner picks another process
                self.s = outro
        s.mem.gravar = grava
        tabs.r_puxar(None, {'tipo': 'ffn_down_exps'})
        self.espera(erro='changed in the middle')
        est = json.load(open(self.p + '/estado.json'))
        self.assertEqual((list(est['editados']), [est['carga'][f'blk.{i}.ffn_down_exps.weight'] for i in range(4)]), (['blk.1.ffn_down_exps.weight'], [True, False, False, False]))
        self.s = self.sobe()                                                           # back: the half-done part is empty and can be emptied for good
        tabs.r_esvaziar(None, {'de': 1})
        self.espera()
        self.assertEqual((self.s.est['editados'], any(self.na_gpu('blk.1.ffn_down_exps.weight')[32:])), ({}, False))

    def test_falha_em_peca_do_arquivo_devolve_o_disco(self):
        self.cria()
        s, n = self.sobe(), 'per_layer_token_embd.weight'
        blocos = lambda: os.stat(self.p + '/esq/m.gguf').st_blocks
        antes, conta, pw = blocos(), [], os.pwrite

        def pwrite(fd, d, p):
            conta.append(1)
            if len(conta) == 6:
                raise OSError(28, 'disk full')
            return pw(fd, d, p)
        with patch.object(tabs, 'PED', 300_000), patch.object(tabs.os, 'pwrite', pwrite):
            tabs.r_puxar(None, {'tipo': n})
            self.espera(erro='disk full')
        self.assertLessEqual(blocos(), antes + 16)
        # panel crash halfway: the mark stayed, the bytes too; emptying finds them and gives them back
        arq, pos = tabs._original(s, n)
        with open(self.p + '/esq/m.gguf', 'r+b') as f:
            f.seek(pos + 32)
            f.write(b'z' * 1_000_000)
        self.assertGreater(blocos(), antes + 1000)
        self.assertEqual(tabs.r_esvaziar(None, {'tipo': n})['pecas'], 1)
        self.espera()
        self.assertLessEqual(blocos(), antes + 16)

    def test_recriado_com_motor_no_ar(self):
        self.cria()
        self.sobe()
        ino = os.stat(self.p + '/esq/m.gguf').st_ino
        linha = lambda i, x='': open(f'{self.p}/proc/{PID}/maps', 'w').write(f'7f00-7f99 r--p 00000000 08:01 {i}    /esq/m.gguf{x}\n')
        linha(ino)
        self.assertFalse(tabs.partial_load_r_estado(None, {})['esqueleto']['trocado'])
        tabs.partial_load_r_criar(None, {'real': self.p + '/real/m.gguf', 'pasta': self.p + '/esq', 'reais': []})
        self.espera(tabs.JOB_CRIAR)
        self.assertIn('restart it', tabs.JOB_CRIAR['passo'])
        linha(ino, ' (deleted)')
        self.assertTrue(tabs.partial_load_r_estado(None, {})['esqueleto']['trocado'])
        self.recusa(lambda: tabs.r_puxar(None, {'tudo': 1}), 'Restart the engine')

    def test_real_estragado_nao_derruba_o_painel(self):
        self.cria()
        self.sobe()
        tabs.r_puxar(None, {'de': 0})
        self.espera()
        with open(self.p + '/real/m.gguf', 'r+b') as f:
            f.truncate(100)
        s = self.sobe()
        d = tabs.partial_load_r_estado(None, {})
        self.assertTrue(d['erro_esqueleto'])
        self.assertEqual((d['esqueleto']['cheias'], d.get('erro')), (1, None))
        self.assertIsNotNone(srv.a_ler(s, {'t': 'token_embd.weight'}))                 # the other tabs keep working
        with patch.object(tabs, '_esq', side_effect=RuntimeError('anything')):
            tabs.ajustar(s)
        self.assertIn('anything', s.carga_erro)

    def test_convertida_fora_da_conta(self):
        """A skeleton made without the list: the ones the engine converted are not part of 'tudo' nor of the count."""
        self.cria(reais=[])
        self.sobe()
        for i in range(4):
            self.s.ende.pop(f'blk.{i}.attn_gate.weight')
            self.s.est.get('carga', {}).pop(f'blk.{i}.attn_gate.weight', None)
        d = tabs.partial_load_r_estado(None, {})['esqueleto']
        self.assertEqual((d['total'], d['convertidos'], 'attn_gate' in d['tipos']), (6, 4, False))
        self.assertEqual(tabs.r_puxar(None, {'tudo': 1})['pecas'], 6)
        self.espera()
        self.assertEqual(tabs.partial_load_r_estado(None, {})['esqueleto']['cheias'], 6)

    def test_carregando(self):
        self.cria()
        self.sobe().est['carregando'] = True
        self.recusa(lambda: tabs.r_puxar(None, {'tudo': 1}), 'still loading')

    def test_edicao_salva_no_modelo_inteiro(self):
        """Loading on a skeleton an edit made on the whole model: the full part takes it, the empty one is skipped and reported."""
        nomes = ['blk.0.ffn_down_exps.weight', 'blk.1.ffn_down_exps.weight']
        with patch.object(srv, 'EDICOES', self.p + '/edicoes'):
            for n in nomes:
                pv.tomar(self.s, 'Editor', n)
                self.s.mem.gravar(self.s.ende[n] + 1440, b'\7' * 144)
                self.s.marcar(n, 'edicao')
            srv.a_salvar(self.s, {'nome': 'e'})
            for n in nomes:
                pv.posse_restaurar(self.s, n)
            self.cria()
            s = self.sobe()
            tabs.r_puxar(None, {'de': 0})
            self.espera()
            self.assertEqual(srv.a_carregar(s, {'nome': 'e'}), {'tensores': 1, 'puladas': 1})
        b = self.bytes[nomes[0]][2]
        self.assertEqual(self.na_gpu(nomes[0]), b[:1440] + b'\7' * 144 + b[1584:])
        self.assertFalse(any(self.na_gpu(nomes[1])[32:]))


class Servidor(unittest.TestCase):
    def test_registro(self):
        with patch.object(tabs, 'partial_load_SRV', None), patch.object(srv, 'SEM_TRAVA', set()), patch.object(srv, 'SO_DONO', set()):
            tabs.partial_load_ligar(srv)
            self.assertEqual((srv.SEM_TRAVA, tabs.partial_load_SRV), (set(tabs.partial_load_rotas()), srv))
            livres = set(tabs.partial_load_rotas()) - srv.SO_DONO
        self.assertEqual(livres, {'partial_load_estado', 'partial_load_rastro', 'partial_load_disco', 'partial_load_convertidos'})
        for n, f in tabs.partial_load_rotas().items():
            self.assertIs(srv.ROTAS[n], f)

    def test_sessao_ajusta_antes_de_valer(self):
        nova = type('S', (), {'mem': type('M', (), {})(), 'pid': 5, 'inicio': '1', 'est': {}})()
        ses, vistas = {'s': None, 'pid': None}, []
        with patch.object(srv, 'SES', ses), patch.object(pv, 'achar_processo', lambda p=None: (5, '/m', '1')), patch.object(pv, 'Sessao', lambda pid, escrever: nova), \
                patch.object(tabs, 'ajustar', lambda s: vistas.append((s, ses['s']))):
            self.assertIs(srv.sessao(), nova)
        self.assertEqual(vistas, [(nova, None)])

    def test_nada_desta_maquina(self):
        for a in ('partial_load.py', 'partial_load.html'):
            t = _trecho(a)
            for x in ('/home/', '/root/', '8091', '8198', '/etc/', 'docker', 'Qwen'):
                self.assertNotIn(x, t, a)


# ===== debugger (was teste_debugger.py) =====
class Debugger(unittest.TestCase):
    """The conversation with the engine through the control directory, with a fake engine that follows the same protocol."""
    C, F, D = 4, 4, 40

    def setUp(self):
        import numpy as np
        self.np, self.d, self.m = np, tempfile.mkdtemp(), tabs
        self.addCleanup(shutil.rmtree, self.d, True)
        self.motor = {'pid': 1, 'porta': 1, 'pasta': self.d, 'camadas': self.C, 'fluxos': self.F, 'dim': self.D, 'reduzido': True, 'mtp': False}
        self.fechou, m = [], self.m
        self.srv = types.SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set(), DEPURANDO=False, _diario=lambda **k: None,
                                         sandbox=types.SimpleNamespace(PORTA_MODELO=8091, fechar=self.fechou.append))
        for p in (patch.object(m, 'debugger_SRV', self.srv), patch.object(m, '_dep_motor', lambda: self.motor), patch.object(pv, 'fim', teste_unificacao_Base.fim),
                  patch.object(m, 'DEP_DIR', self.d + '/kept'), patch.object(m, '_dep_desde', lambda pid: (77, 5.)),
                  patch.dict(m.DEP, rodando=True, paradas=[2], alteracoes=[], texto='', erro='', base='', base_pronta=False, provas={}, registro=[], caiu=False),
                  patch.dict(m.DEP_X, motor=self.motor, evento=None, estado=None, orig=None, chave=None, copia=None, pausar=False, fechar=False, base=0, seq=0,
                             solo=False, quem=None, lido=0, de=0, reg_n=0, tela=0, anda={}, principal=False)):
            p.start()
            self.addCleanup(p.stop)
        self.x = np.random.default_rng(3).normal(size=(self.C, self.D)).astype('<f4')
        open(self.d + '/status', 'w').write('seq 7\nerror \n')

    def para(self, i, camada=2, erro='', passada=1, tipo='stop', motivo='breakpoint'):
        x = self.x.copy()
        x[camada + 1:] = 0
        open(self.d + '/stop.bin', 'wb').write(b'\0' * struct.calcsize(self.m.DEP_CAB) + x.tobytes())
        open(self.d + '/event', 'w').write(f'id {i}\nkind {tipo}\nreason {motivo}\nerror {erro}\nseq 1\nlayer {camada}\nposition 9\nphase generation\ntoken 5\npass {passada}\n')

    def comando(self):
        return dict(l.split(' ', 1) for l in open(self.d + '/command').read().splitlines())

    def responde(self, i, **k):
        """The fake engine: when the command arrives, it announces again with another number."""
        def roda():
            for _ in range(400):
                if os.path.exists(self.d + '/command'):
                    return self.para(i, **k)
                time.sleep(.005)
        t = threading.Thread(target=roda, daemon=True)
        t.start()
        self.addCleanup(t.join)

    def manda(self, faz, i, **k):
        return self.m.r_dep_comando(None, {'faz': faz, 'id': i, **k})

    def test_le_a_parada_e_o_estado(self):
        self.para(1)
        v = self.m._dep_vista()
        n = self.np.linalg.norm
        self.assertTrue(v['parado'])
        self.assertEqual((v['evento']['camada'], v['evento']['posicao'], len(v['estado']['mudou'])), (2, 9, 3))
        self.assertAlmostEqual(v['estado']['mudou'][2], float(n(self.x[2].astype(float) - self.x[1]) / n(self.x[1].astype(float))), places=3)
        self.assertAlmostEqual(v['estado']['fluxos'][3], float(n(self.x[2][30:])), places=2)
        i, f, k, val = v['estado']['maiores'][0]
        self.assertEqual((i, i), (int(self.np.abs(self.x[2]).argmax()), f * 10 + k))
        json.dumps(v)

    def test_continuar_e_passo_levam_o_numero_da_parada(self):
        self.para(4)
        self.manda('continuar', 4)
        self.assertEqual(self.comando(), {'id': '4', 'do': 'continue'})
        self.manda('passo', 4)
        self.assertEqual(self.comando(), {'id': '4', 'do': 'step'})
        for faz, i in (('passo', 3), ('nada', 4)):
            with self.assertRaises(SystemExit):
                self.manda(faz, i)

    def test_alterar_e_desfazer(self):
        self.para(1)
        o = self.x[2].copy()
        self.m._dep_le()
        self.x[2][7] = 5
        self.responde(2)
        self.manda('valor', 1, indice=7, valor='5')
        self.assertEqual(self.np.fromfile(self.d + '/inject.bin', '<f4').tolist(), self.x[2].tolist())
        self.assertTrue(self.m._dep_vista()['estado']['alterado'])
        os.remove(self.d + '/command')
        self.x[2] = o
        self.responde(3)
        self.manda('desfazer', 2)
        self.assertEqual(self.np.fromfile(self.d + '/inject.bin', '<f4').tolist(), o.tolist())
        self.assertFalse(self.m._dep_vista()['estado']['alterado'])

    def test_um_fluxo_vira_a_mascara_dele(self):
        self.para(1)
        self.responde(2)
        self.manda('escalar', 1, fator='0,5', fluxo='2')
        self.assertEqual(self.comando(), {'id': '1', 'do': 'edit', 'op': 'scale', 'alpha': '0.5', 'streams': '4'})

    def test_recusa_do_motor_chega_na_tela_e_nao_conta_como_alteracao(self):
        self.para(1)
        self.responde(2, erro='the edit gives a value that is not finite')
        with self.assertRaises(SystemExit) as e:
            self.manda('escalar', 1, fator=2)
        self.assertIn('not finite', e.exception.msg)
        self.assertEqual(self.m.DEP['alteracoes'], [])

    def test_pausar_arma_a_camada_0_e_volta_ao_que_era(self):
        self.m.r_dep_pausar(None, {})
        self.assertIn('stop 0\n', open(self.d + '/control').read())
        self.para(1, camada=0)
        self.m._dep_le()
        self.assertIn('stop 2\n', open(self.d + '/control').read())

    def test_parar_desarma_e_solta(self):
        self.para(1)
        self.manda('parar', 1)
        self.assertNotIn('stop', open(self.d + '/control').read())
        self.assertEqual(self.comando()['do'], 'detach')

    def test_modelo_que_nao_sabe_parar_ou_com_rascunho(self):
        for mt in (None, {**self.motor, 'mtp': True}):
            with patch.object(self.m, '_dep_motor', lambda: mt), self.assertRaises(SystemExit):
                self.m.r_dep_rodar(None, {'texto': 'oi', 'paradas': [1]})

    def test_no_principal_a_porta_fecha_antes_e_abre_no_fim_mesmo_com_erro(self):
        self.motor['porta'] = 8091
        visto = []

        def nega(*a, **k):
            visto.append((list(self.fechou), self.srv.DEPURANDO))
            raise OSError('no network')
        with patch.object(self.m.urllib.request, 'urlopen', nega), self.assertRaises(OSError):
            self.m._dep_roda('oi', True)
        self.assertEqual(visto, [(['debugger'], True)])
        self.m._dep_fim(True)
        self.assertFalse(self.srv.DEPURANDO)
        self.assertNotIn('stop', open(self.d + '/control').read())

    def test_so_o_dono(self):
        self.m.debugger_ligar(self.srv)
        self.addCleanup(setattr, self.m, 'debugger_SRV', self.m.debugger_SRV)
        self.assertEqual(self.srv.SO_DONO, {'debugger_rodar', 'debugger_paradas', 'debugger_pausar', 'debugger_comando'})

    # ---- log, proofs, comparison and coming back after the panel goes down
    def avisa(self, i, tipo, motivo, camada=2, passada=1):
        """One line of the engine's history, as it writes it."""
        with open(self.d + '/events.log', 'a') as f:
            f.write('\t'.join([f'id {i}', f'kind {tipo}', f'reason {motivo}', 'error ', 'seq 1', f'layer {camada}', 'position 9', 'phase generation', 'token 5',
                               f'pass {passada}', 'session 1', 'wait 60', f'time_ms {1000 * i + 5}']) + '\n')

    def ouve(self):
        acabou = threading.Event()
        acabou.set()
        self.m._dep_ouve(acabou)
        return set(self.m.DEP['provas'])

    def test_registro_guarda_todos_os_avisos_com_o_horario_do_motor(self):
        for i, (k, r) in enumerate((('stop', 'breakpoint'), ('run', 'step'), ('stop', 'step'), ('timeout', 'no command')), 1):
            self.avisa(i, k, r, camada=2 + (i > 2))
        self.assertEqual(self.ouve(), {'parou', 'passo', 'sozinho'})
        r = self.m.DEP['registro']
        self.assertEqual([(e['id'], e['t'], e['camada']) for e in r], [(1, 1.005, 2), (2, 2.005, 2), (3, 3.005, 3), (4, 4.005, 3)])
        self.assertEqual([json.loads(l) for l in open(self.d + '/kept/log.jsonl')], r)
        self.ouve()
        self.assertEqual(len(self.m.DEP['registro']), 4)

    def test_passo_que_pulou_camada_ou_aviso_recusado_nao_provam_nada(self):
        self.avisa(1, 'stop', 'refused')
        self.avisa(2, 'run', 'step', camada=0)
        self.avisa(3, 'stop', 'step', camada=2)
        self.assertEqual(self.ouve(), {'parou'})

    def test_seguiu_do_mesmo_ponto_exige_a_mesma_passada_e_texto_novo(self):
        self.avisa(1, 'stop', 'breakpoint', passada=4)
        self.avisa(2, 'run', 'continue', passada=5)
        self.ouve()
        self.m.DEP['texto'] += 'a'
        self.assertEqual(self.ouve(), {'parou'})
        self.avisa(3, 'stop', 'breakpoint', passada=6)
        self.avisa(4, 'run', 'continue', passada=6)
        self.assertEqual(self.ouve(), {'parou'})
        self.m.DEP['texto'] += 'b'
        self.assertEqual(self.ouve(), {'parou', 'continuou'})

    def test_mexeu_so_vale_pelo_que_se_le_de_volta(self):
        self.para(1)
        self.m._dep_le()
        for i, muda in ((2, 0), (3, 5)):
            self.x[2][7] += muda
            self.para(i, motivo='edited')
            self.m._dep_le()
            self.assertEqual('mexeu' in self.m.DEP['provas'], bool(muda))

    def test_prazo_curto_e_so_a_tela_aberta_renova(self):
        self.m._dep_controle([2])
        self.assertIn('wait 60\n', open(self.d + '/control').read())
        self.ouve()
        self.assertFalse(os.path.exists(self.d + '/alive'))
        self.m.DEP_X['tela'] = time.time()
        self.ouve()
        self.assertTrue(os.path.exists(self.d + '/alive'))

    def roda(self, sem, com, mexe=False, texto='oi'):
        """One whole question, with the fake engine stopping only when a breakpoint is armed."""
        def abre(r, timeout=0):
            if isinstance(r, str):
                return io.BytesIO(b'{"data":[{"id":"m"}]}')
            armado = 'stop' in open(self.d + '/control').read()
            pedidos.append(armado)
            if armado:
                self.avisa(1, 'stop', 'breakpoint')
                self.para(1)
                self.m._dep_le()
                if mexe:
                    self.m.DEP['alteracoes'].append({'faz': 'escalar'})
                self.para(2, tipo='run')
                self.avisa(2, 'run', 'continue')
                time.sleep(.1)
            return io.BytesIO(b''.join(b'data: ' + json.dumps({'choices': [{'text': x}]}).encode() + b'\n' for x in (com if armado else sem)))
        pedidos = []
        with patch.object(self.m.urllib.request, 'urlopen', abre):
            self.m._dep_roda(texto, False)
        return pedidos

    def test_compara_com_a_resposta_sem_parar_e_o_controle(self):
        for com, mexe, vale in (('abc', False, True), ('abd', False, False), ('abc', True, False)):
            self.m.DEP.update(texto='', base='', base_pronta=False, alteracoes=[], provas={})
            self.assertEqual(self.roda('abc', com, mexe), [False, True])
            self.assertEqual((self.m.DEP['base'], self.m.DEP['base_pronta'], self.m.DEP['texto']), ('abc', True, com))
            self.assertEqual('controle' in self.m.DEP['provas'], vale)

    def test_sem_parada_marcada_roda_uma_vez_so(self):
        self.m.DEP['paradas'] = []
        self.assertEqual(self.roda('abc', 'abc'), [False])
        self.assertEqual((self.m.DEP['texto'], self.m.DEP['base'], self.m.DEP['provas']), ('abc', '', {}))

    def test_durante_a_resposta_sem_parar_nada_arma_parada(self):
        self.m.DEP_X['solo'] = True
        self.m._dep_controle([])
        self.m.r_dep_paradas(None, {'paradas': [1]})
        with self.assertRaises(SystemExit):
            self.m.r_dep_pausar(None, {})
        self.assertNotIn('stop', open(self.d + '/control').read())
        self.assertEqual(self.m.DEP['paradas'], [1])

    def cai(self):
        """The panel dies with the engine held and one edit made; only what is on disk is left."""
        m = self.m
        m.debugger_SRV = self.srv
        m._dep_liga(self.motor)
        self.avisa(1, 'stop', 'breakpoint')
        self.para(1)
        self.ouve()
        o = m.DEP_X['orig'].copy()
        m.DEP['alteracoes'].append({'faz': 'escalar', 'camada': 2})
        m._dep_manda(m.DEP_X['evento'], do='edit', op='scale', alpha='0.0')
        self.x[2] = 0
        self.avisa(2, 'stop', 'edited')
        self.para(2, motivo='edited')
        self.ouve()
        m._dep_guarda()
        m.DEP.update(rodando=False, registro=[], provas={}, alteracoes=[])
        m.DEP_X.update(evento=None, estado=None, orig=None, chave=None, quem=None, lido=0, anda={})
        return o

    def test_painel_volta_com_o_motor_ainda_parado(self):
        o, m = self.cai(), self.m
        m._dep_retoma()
        for _ in range(100):
            v = m._dep_vista()
            if v['parado'] and v['estado']:
                break
            time.sleep(.02)
        self.assertTrue(v['parado'] and v['caiu'] and v['rodando'])
        self.assertEqual([e.get('id') for e in v['registro'] if e['quem'] == 'motor'], [1, 2])
        self.assertEqual(v['registro'][-1]['tipo'], 'voltou')
        self.assertTrue({'ligou', 'parou', 'mexeu'} <= set(v['provas']))
        self.assertTrue(v['estado']['alterado'])                         # the original came from disk: undo still works
        self.assertEqual(m.DEP_X['orig'].tolist(), o.tolist())
        self.avisa(3, 'timeout', 'no command')
        self.para(3, tipo='timeout')
        for _ in range(300):
            if not m.DEP['rodando']:
                break
            time.sleep(.02)
        self.assertFalse(m.DEP['rodando'])
        self.assertIn('sozinho', m.DEP['provas'])
        self.assertNotIn('stop', open(self.d + '/control').read())
        self.assertFalse(json.load(open(self.d + '/kept/state.json'))['rodando'])

    def test_motor_trocado_nao_herda_registro_nem_marcas(self):
        self.cai()
        with patch.object(self.m, '_dep_desde', lambda pid: (78, 5.)):
            self.m._dep_retoma()
        self.assertEqual((self.m.DEP['rodando'], self.m.DEP['registro'], self.m.DEP['provas']), (False, [], {}))

    def test_a_porta_nao_reabre_enquanto_depura(self):
        """The watcher that reopens the model port when nothing is edited must wait for the debugger."""
        for depurando in (False, True):
            falso = types.SimpleNamespace(SES={'s': types.SimpleNamespace(est={'editados': {}})}, ENSAIO={'info': None}, DEPURANDO=depurando)
            with patch.object(sandbox, 'SRV', falso), patch.object(measurements, '_arq', lambda n: self.d + '/' + n):
                self.assertEqual(sandbox._limpo(), not depurando)

    def test_registro_no_servidor(self):
        for n, f in tabs.debugger_rotas().items():
            self.assertIs(srv.ROTAS[n], f)
        self.assertIn(b'<title>Debugger - Live weights</title>', srv._pagina('debugger.html'))

    def test_nada_desta_maquina(self):
        for a in ('debugger.py', 'debugger.html'):
            t = _trecho(a)
            for x in ('/home/', '/root/', '8198', '/etc/', 'docker'):
                self.assertNotIn(x, t, a)


# ===== pulse (was teste_pulse.py) =====
import layer_reader


class PulseMap(unittest.TestCase):
    """The paths in 2 axes: only math, with made-up states where we know where each path goes."""
    C, D = 6, 32

    def setUp(self):
        g = np.random.default_rng(5)
        self.desvio = np.linalg.qr(g.standard_normal((self.D, self.C)))[0].T                    # one direction per layer
        base = g.standard_normal((self.C, self.D)) * .5
        L = self.L = object.__new__(layer_reader.Leitor)
        L.C, L.lente = self.C, SimpleNamespace(peca=lambda i: f'p{i}')
        est = lambda s: (base + s * self.desvio + .05 * g.standard_normal((self.C, self.D))).astype(np.float32)
        L.cam = {'certa': {'tk': [9, 1, 2, 3, 4, 5], 'n0': 1, 'H': {i: est(0 if i <= 2 else -1) for i in range(5)}},
                 'dele': {'tk': [9, 1, 2, 7, 8, 6], 'n0': 1, 'H': {i: est(1) for i in (3, 4)}}}
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.arq = os.path.join(self.dir, 'm.npz')

    def test_axis_separates_the_paths(self):
        l = self.L.mapa({'arquivo': self.arq})['linhas']
        self.assertEqual([(x['de'], x['i'], x['w']) for x in l], [('comum', 0, 'p1'), ('comum', 1, 'p2'), ('comum', 2, 'p3'), ('certa', 3, 'p4'), ('certa', 4, 'p5'), ('dele', 3, 'p8'), ('dele', 4, 'p6')])
        for c in range(self.C):
            v = lambda d: [x['p'][c][0] for x in l if x['de'] == d]
            self.assertGreater(min(v('dele')), max(v('certa') + v('comum')))                     # the detour is always on the same side
        z = np.load(self.arq)
        self.assertGreater(np.abs((z['base'][0] * self.desvio).sum(1)).min(), .8)

    def test_provisional_does_not_jump(self):
        c = self.L.cam['certa']
        dele = self.L.cam.pop('dele')
        a = self.L._ate_aqui(dict(c, H={i: c['H'][i] for i in range(4)}), 'certa')
        self.assertIs(self.L.cam['certa'], c)
        self.assertEqual([(x['de'], x['i']) for x in a], [('certa', i) for i in range(4)])
        b = self.L._ate_aqui(c, 'certa')
        self.assertGreater((np.array([x['p'] for x in a]) * np.array([x['p'] for x in b[:4]])).sum(), 0)
        self.assertEqual(self.L._ate_aqui(dict(c, H={0: c['H'][0]}), 'certa'), [])
        d = self.L._ate_aqui(dict(dele, H={3: dele['H'][3]}), 'dele')
        self.assertEqual([x['de'] for x in d], ['comum'] * 3 + ['certa'] * 2 + ['dele'])
        self.assertFalse(os.path.exists(self.arq))

    def test_same_place_if_nothing_changed(self):
        l = self.L.mapa({'arquivo': self.arq})['linhas']
        self.L.cam['agora'] = dict(self.L.cam['certa'], H={i: h for i, h in self.L.cam['certa']['H'].items() if i >= 2})
        n = self.L.mapa({'arquivo': self.arq, 'agora': 'agora'})['linhas']
        self.assertEqual([x['de'] for x in n], ['agora'] * 3)
        self.assertLess(np.abs(np.array([x['p'] for x in n]) - np.array([x['p'] for x in l if x['de'] in ('comum', 'certa') and x['i'] >= 2])).max(), .002)

    def test_direction_points_to_the_detour(self):
        a = os.path.join(self.dir, 'd.npy')
        r = self.L.direcao({'desvio': 'dele', 'certa': 'certa', 'arquivo': a})
        self.assertEqual((r['separa'], len(r['distancia'])), (2, self.C))
        self.assertGreater((np.load(a) * self.desvio).sum(1).min(), .7)
        self.L.cam['dele']['tk'] = self.L.cam['certa']['tk']
        with self.assertRaises(RuntimeError):
            self.L.direcao({'desvio': 'dele', 'certa': 'certa', 'arquivo': a})

    def test_reads_the_addresses_gdb_printed(self):
        s = 'RES=0x10 N=5 DIM=8192 FL=4\nRES=0x99 N=5 DIM=8192 FL=4\nTOPK=0x20 PESO=0x30 K=8\nSOMA=0x10\nSOMA=0x10\n'
        self.assertEqual(layer_reader.le_rota(s), {'res': '0x10', 'dim': 8192, 'fluxos': 4, 'idx': '0x20', 'peso': '0x30', 'k': 8})
        for ruim in ('', s.replace('TOPK', 'x'), s + 'SOMA=0x77\n'):
            with self.assertRaises(RuntimeError):
                layer_reader.le_rota(ruim)

    def test_a_torn_copy_does_not_count(self):
        h, v = np.ones(64, np.float32), []
        self.assertFalse(layer_reader.firme(v, h))
        torta = h.copy()
        torta[:8] = 3
        self.assertFalse(layer_reader.firme(v, torta))
        self.assertTrue(layer_reader.firme(v, h * 1.001))
        self.assertFalse(layer_reader.firme(v, h * np.nan))


class PulseCase(unittest.TestCase):
    """The drawing never gets in the way of the pulse, and the saved case carries its own."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        for p in (patch.object(tabs, 'CASOS', self.dir), patch.object(tabs, 'CASO', {'id': '20260101-000000'}), patch.object(pv, 'fim', teste_unificacao_Base.fim),
                  patch.object(pv, 'iniciar', lambda job, fn, quem, oque, antes: antes())):
            p.start()
            self.addCleanup(p.stop)
        self.q = {'pergunta': 'p', 'certa': 'c', 'pulso': True}

    def le(self, i):
        return tabs.pulse_r_mapa(None, {'id': i})['linhas']

    def test_keeps_and_adds_the_edit(self):
        L = SimpleNamespace(pede=lambda cmd, **k: {'linhas': [{'de': k.get('agora') or 'certa', 'i': 1}]})
        tabs._pulse_mapa(L)
        self.assertEqual((tabs.CASO['mapa'], [x['de'] for x in self.le('20260101-000000')]), (1, ['certa']))
        for _ in range(2):
            tabs._pulse_mapa(L, 'agora')
            self.assertEqual((tabs.CASO['mapa'], [x['de'] for x in self.le('20260101-000000')]), (2, ['certa', 'agora']))

    def test_draft_only_of_the_case_on_screen(self):
        with patch.object(tabs, 'RASCUNHO', {'id': '20260101-000000', 'n': 3, 'linhas': [1]}), patch.dict(tabs.pulse_JOB, rodando=True):
            r = lambda i: tabs.pulse_r_mapa(None, {'id': i, 'rascunho': 1})['linhas']
            self.assertEqual((r('20260101-000000'), r('20260102-000000'), tabs.pulse_r_estado(None, {})['rascunho']), ([1], [], 3))
            tabs.CASO['id'] = '20260102-000000'
            self.assertEqual(tabs.pulse_r_estado(None, {})['rascunho'], 0)

    def test_a_failed_drawing_does_not_stop_the_pulse(self):
        def cai(cmd, **k):
            raise RuntimeError('down')
        tabs._pulse_mapa(SimpleNamespace(pede=cai))
        self.assertEqual((tabs.CASO['mapa'], self.le('20260101-000000')), (0, []))

    def test_another_pulse_takes_only_the_original_paths(self):
        velho = '20260101-000000'
        for f in ('.npy', '.mapa.npz'):
            open(os.path.join(self.dir, velho + f), 'w').close()
        json.dump({'linhas': [{'de': 'certa'}, {'de': 'agora'}]}, open(os.path.join(self.dir, velho + '.mapa'), 'w'))
        tabs.CASO.update(pergunta='p', certa='c', base='', palavras=[{'i': 1}], fim={'quando': 'x'}, mapa=2)
        tabs.pulse_r_iniciar(None, self.q)
        self.assertNotEqual(tabs.CASO['id'], velho)
        self.assertEqual((tabs.CASO['mapa'], [x['de'] for x in self.le(tabs.CASO['id'])]), (1, ['certa']))
        self.assertEqual(len(self.le(velho)), 2)
        self.assertEqual(tabs._lista(), [])                                                    # the drawing does not count as a saved case

    def test_refuses_what_is_missing(self):
        for q in ({'pergunta': 'p'}, dict(self.q, dose=9), dict(self.q, dose='x'), dict(self.q, conferir='\n'.join(f'q{i}' for i in range(15)))):
            with self.assertRaises(SystemExit):
                tabs.pulse_r_iniciar(None, q)
        for r in (tabs.r_abrir, tabs.pulse_r_mapa):
            with self.assertRaises(SystemExit):
                r(None, {'id': '../x', 'rascunho': ''})


class PulseRun(unittest.TestCase):
    """The whole pulse over a made-up model: ablation in layers 5 and 6 raises the chance of the right words, and with both the answer is right."""
    C, BONS = 12, (5, 6)

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        g = np.random.default_rng(2)
        self.V = g.standard_normal((self.C, 32)).astype(np.float32)
        self.V /= np.linalg.norm(self.V, axis=1, keepdims=True)
        np.save(os.path.join(self.dir, '20260101-000000.npy'), self.V)
        self.posto, self.passos = {}, []
        caso = {'id': '20260101-000000', 'pergunta': 'main', 'certa': 'one two three', 'conferir': ['near'], 'dose': 2., 'separa': 1, 'ponto': 1, 'centro': 2,
                'acerto': {'main': ['million'], 'near': ['seoul']}, 'errou': {'main': ['consult']}, 'distancia': [.1 + .01 * k for k in range(self.C)],
                'palavras': [{'i': i, 'p': f'w{i}', 'chance': .9 if not i else .01, 'ln': -4. if i else -.1} for i in range(3)]}

        def poe(c, vetor=None, forca=0):
            self.posto[c] = float(np.dot(vetor, self.V[c]) * forca) if forca else 0.

        for p in (patch.object(tabs, 'CASOS', self.dir), patch.object(tabs, 'CASO', caso), patch.object(tabs, '_pulse_poe', poe), patch.object(tabs, '_pecas', lambda k: [f'blk.{k}.x']),
                  patch.object(tabs, 'pulse_SRV', SimpleNamespace(TRAVA=contextlib.nullcontext(), sessao=lambda: None)), patch.object(tabs, '_resposta', self.resposta),
                  patch.object(tabs, 'SORTEIOS', 3)):
            p.start()
            self.addCleanup(p.stop)
        self.L = SimpleNamespace(camadas=self.C, pede=self.pede)
        self.c = caso

    def forca(self):
        return sum(min(self.posto.get(k, 0), 2.) for k in self.BONS)

    def pede(self, cmd, **q):
        self.passos.append(tabs.pulse_JOB['passo'])
        if cmd == 'placar':
            return {'ln': [-4 + self.forca() for _ in q['palavras']], 'prefere': [0 for _ in q['palavras']]}
        return {'palavras': [{'i': i, 'chance': .5} for i in (q.get('quais') or [])]}

    def resposta(self, p, n=90):
        return 'Seoul' if p == 'near' else 'about 20 million' if self.forca() > 3.5 else 'please consult the archives'

    def test_finds_the_two_layers_and_gives_back(self):
        tabs._pulso(self.L)
        self.assertEqual([(a['camada'], a['modo']) for a in self.c['ajuste']], [(5, 'afrouxar'), (6, 'afrouxar')])
        self.assertEqual((self.c['acaso_acertos'], self.c['contra']['perdeu'], self.c['fim']['parou']), ([0, 3], 0, False))
        r = {x['pergunta']: x for x in self.c['conferir_res']}
        self.assertEqual(r['main']['ok'], {'antes': False, 'depois': True, 'acaso': False})
        json.dumps(self.c)

    def test_the_screen_understands_every_step(self):
        """The scene reads the layer from the sentence of the step: a sentence it does not know would leave the light still."""
        tabs._pulso(self.L)
        h = _trecho('pulse.html')
        faixa, camada = (re.compile(re.search(x, h).group(1)) for x in (r'm=/(\^scanning.*?\$)/', r'm=/(\^pulse .*?\$)/'))
        p = [x for x in dict.fromkeys(self.passos) if x]
        self.assertEqual(sum(bool(faixa.match(x)) for x in p), 3)
        self.assertGreaterEqual(sum(bool(camada.match(x)) for x in p), 4)
        for x in p:
            self.assertEqual(x.startswith('scanning'), bool(faixa.match(x)), x)
            self.assertEqual(x.startswith('pulse'), bool(camada.match(x)), x)

    def test_nothing_kept_when_the_answer_stays_wrong(self):
        with patch.object(tabs, '_resposta', lambda p, n=90: 'Seoul' if p == 'near' else 'please consult the archives'):
            tabs._pulso(self.L)
        self.assertEqual((self.c['ajuste'], self.c['reprovado']), ([], True))
        self.assertEqual(self.forca(), 0)

    def test_stops_before_editing_if_already_right(self):
        with patch.object(tabs, '_resposta', lambda p, n=90: 'about 20 million'), patch.object(pv, 'fim', teste_unificacao_Base.fim):
            with self.assertRaises(SystemExit):
                tabs._pulso(self.L)
        self.assertEqual(self.posto, {})


class PulseServer(unittest.TestCase):
    def test_routes_and_owner(self):
        for n, f in tabs.pulse_rotas().items():
            self.assertIs(srv.ROTAS[n], f)
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        with patch.object(tabs, 'pulse_SRV', None):
            tabs.pulse_ligar(s)
        self.assertEqual(set(tabs.pulse_rotas()) - s.SO_DONO, {'pulse_estado', 'pulse_mapa', 'pulse_medidas', 'pulse_canais'})
        self.assertIn(b'<title>Pulse - Live weights</title>', srv._pagina('pulse.html'))

    def test_two_directions_on_one_matrix(self):
        """Starting from a saved edit puts two directions on the same matrix: each one is inverted, and the shared part does not count twice."""
        a, b = np.array([1., 0, 0]), np.array([1., 1, 0])
        q = np.linalg.qr(np.array([a, b]).T)[0].T
        W = np.random.default_rng(1).standard_normal((3, 5))
        N = W - q.T @ (np.array([[2.], [2.]]) * (q @ W))
        np.testing.assert_allclose(q @ N, -(q @ W), atol=1e-9)
        np.testing.assert_allclose(N[2], W[2], atol=1e-9)

    def test_nothing_of_this_machine(self):
        for t in (_trecho('pulse.py'), _trecho('pulse.html'), open(layer_reader.__file__, encoding='utf-8').read()):
            for x in ('/home/', '/root/', '8198', '/etc/', 'docker'):
                self.assertNotIn(x, t)


# ===== trace (was teste_trace.py) =====
class LeitorFalso:
    """A fake model with 6 layers: layer c depends only on its own tensor and on what comes before, as in the real one."""
    C, D, falha, visto, branco, suja = 6, 8, None, None, (), 0
    PECAS = {3: 'blk.3.attn_output.weight'}

    def __init__(self, job, parar):
        self.job, self.parar, self.fechado = job, parar, False

    def pede(self, cmd, **q):
        s = srv.SES['s']
        type(self).visto.append((q['nome'], s.igual(), list(s.est['editados'])))
        if self.falha == q['nome']:
            raise RuntimeError('the reader fell')
        if self.parar.is_set():
            raise tabs.Parado()
        ps, H = q.get('quais') or [0, 1, 2], []
        for p in ps:
            h, l = np.random.default_rng(p).standard_normal(self.D), []
            for c in range(self.C):
                h = h * .9 + 1 + (pv.ler_faixa(s, self.PECAS[c], 0, 8) if c in self.PECAS else 0)
                l.append(h)
            if q['nome'] == 'sem':
                l[1] = l[1] + self.suja
            H.append([x * np.nan for x in l] if p in self.branco else l)
        np.savez(q['guarda'], cheio=np.array(H, np.float32))
        return {'palavras': [{'i': p, 'p': 'a', 'chance': .5, 'quer': 'a', 'quer_chance': .5} for p in ps], 'total': 3}

    def fecha(self):
        self.fechado = True


class CompararBase(teste_unificacao_Base):
    def setUp(self):
        super().setUp()
        am = tabs
        os.makedirs(self.pasta + '/trace/cache')
        LeitorFalso.falha, LeitorFalso.visto, LeitorFalso.branco, LeitorFalso.suja = None, [], (), 0
        self.falas = []
        def fala(t, n):
            self.falas.append(self.s.igual())
            return {'choices': [{'message': {'content': 'answer'}}]}
        for p in (patch.object(am, 'trace_AQUI', self.pasta + '/trace'), patch.object(am, 'trace_SRV', srv), patch.object(tabs, 'LeitorTrace', LeitorFalso), patch.object(srv, '_pedir', fala)):
            p.start()
            self.addCleanup(p.stop)
        am.CMP.update(rodando=False, erro='', res=None)

    def edita(self, nome, n=8):
        t, end = self.s.tensor(nome)
        x = pv.ler_faixa(self.s, nome, 0, n)
        self.s.mem.gravar(end, (x + 1).astype('<f4').tobytes())
        self.s.marcar(nome, 'teste')

    def roda(self):
        tabs.r_comparar(None, {'texto': 'oi?'})
        t0 = time.time()
        while tabs.CMP['rodando'] and time.time() - t0 < 20:
            time.sleep(.01)
        self.assertFalse(tabs.CMP['rodando'])
        return tabs.CMP

    def limpo(self, antes, ed):
        self.assertEqual(bytes(self.s.mem.b), antes)                     # the edit came back byte by byte
        self.assertEqual(self.s.est['editados'], ed)
        self.assertEqual(os.listdir(self.pasta + '/trace/cache'), [])
        self.assertEqual(pv.ocupado(), '')


class Comparar(CompararBase):
    def test_primeira_camada_e_volta(self):
        self.edita('blk.3.attn_output.weight')
        self.edita('blk.44.ffn_down_shexp.weight', 3)
        antes, ed = bytes(self.s.mem.b), copy.deepcopy(self.s.est['editados'])
        r = self.roda()
        self.assertEqual(r['erro'], '')
        self.assertEqual(r['res']['primeira'], 3)
        self.assertEqual(r['res']['camadas'][:3], [0, 0, 0])
        self.assertEqual(r['res']['ruido'], 0)
        self.assertEqual([(n, i) for n, i, _ in LeitorFalso.visto], [('com', False)] * 3 + [('repete', False)] * 2 + [('sem', True)] * 3)
        self.assertTrue(all(e for _, _, e in LeitorFalso.visto))          # 'editados' is never empty: the port does not open in the middle
        self.assertEqual(self.falas, [False, True])
        self.limpo(antes, ed)

    def test_palavra_em_branco_fica_fora(self):
        self.edita('blk.3.attn_output.weight')
        LeitorFalso.branco = (0,)
        r = self.roda()['res']
        self.assertEqual((r['primeira'], r['lidas'], r['ruido']), (3, 2, 0))
        self.assertTrue(np.isfinite(r['camadas']).all())
        LeitorFalso.branco = (0, 1, 2)
        antes, ed = bytes(self.s.mem.b), copy.deepcopy(self.s.est['editados'])
        self.assertIn('another question', self.roda()['erro'])
        self.limpo(antes, ed)

    def test_leitura_suja_nao_vira_resultado(self):
        self.edita('blk.3.attn_output.weight')
        antes, ed = bytes(self.s.mem.b), copy.deepcopy(self.s.est['editados'])
        LeitorFalso.suja = .5                                              # layer 1 shows up changed, before the tensor of layer 3
        r = self.roda()
        self.assertIn('bad reading', r['erro'])
        self.assertIsNone(r['res'])
        self.limpo(antes, ed)

    def test_sem_mudanca_no_caminho(self):
        self.edita('blk.45.ffn_down_shexp.weight', 2)
        self.assertIsNone(self.roda()['res']['primeira'])

    def test_saida_editada_nao_mostra_chance(self):
        self.edita(T)
        r = self.roda()['res']
        self.assertEqual((r['saida'], r['palavras'], r['primeira']), (True, [], None))

    def test_falha_no_meio_devolve(self):
        self.edita('blk.3.attn_output.weight')
        antes, ed = bytes(self.s.mem.b), copy.deepcopy(self.s.est['editados'])
        for falha in ('com', 'repete', 'sem'):
            LeitorFalso.falha = falha
            self.assertIn('fell', self.roda()['erro'])
            self.limpo(antes, ed)

    def test_parar_devolve(self):
        self.edita('blk.3.attn_output.weight')
        antes, ed = bytes(self.s.mem.b), copy.deepcopy(self.s.est['editados'])
        with patch.object(tabs, '_cmp_original', side_effect=lambda s, p, f=tabs._cmp_original: (f(s, p), tabs.CMP_PARAR.set())):
            self.assertIn('Stopped', self.roda()['erro'])
        self.limpo(antes, ed)

    def test_parar_vale_na_palavra_seguinte(self):
        self.edita('blk.3.attn_output.weight')
        antes, ed = bytes(self.s.mem.b), copy.deepcopy(self.s.est['editados'])

        def pede(eu, cmd, f=LeitorFalso.pede, **q):
            r = f(eu, cmd, **q)
            tabs.CMP_PARAR.set()
            raise tabs.Parado()                                            # as the real reader does: the answer arrives, the file stays
        with patch.object(LeitorFalso, 'pede', pede):
            self.assertIn('Stopped', self.roda()['erro'])
        self.assertEqual(len(LeitorFalso.visto), 1)
        self.limpo(antes, ed)

    def test_queda_do_painel_no_meio(self):
        self.edita('blk.3.attn_output.weight')
        antes = bytes(self.s.mem.b)
        ps = tabs._cmp_partes(self.s)
        tabs._cmp_guarda(self.s, ps)
        tabs._cmp_original(self.s, ps)
        self.assertTrue(self.s.igual('blk.3.attn_output.weight'))
        with self.assertRaises(SystemExit):
            tabs.r_comparar(None, {'texto': 'oi?'})
        tabs._cmp_volta()                                          # what the panel does when it comes back
        self.assertEqual(bytes(self.s.mem.b), antes)

    def test_modelo_recarregado_no_meio(self):
        self.edita('blk.3.attn_output.weight')
        tabs._cmp_guarda(self.s, tabs._cmp_partes(self.s))
        self.usa().inicio = '2'
        with self.assertRaises(RuntimeError):
            tabs._cmp_volta()
        self.assertTrue(self.s.igual())                                   # nothing was written into the new load
        self.assertEqual(os.listdir(self.pasta + '/trace/cache'), [])

    def test_recusas(self):
        for f in (tabs.r_comparar, tabs.r_breakpoint):
            for q in ({'texto': ''}, {'texto': 'x' * 1501}, {'texto': 'oi'}):  # empty, long, no edit
                with self.assertRaises(SystemExit):
                    f(None, q)
        self.edita('blk.3.attn_output.weight')
        for f in (tabs.r_comparar, tabs.r_breakpoint):
            with pv.reserva('Outro'), self.assertRaises(SystemExit):
                f(None, {'texto': 'oi'})
        self.assertEqual(self.falas, [])


class LeitorEsp:
    """5 words, 6 layers, 8 experts. With layer 3 edited, from word 2 on the layers 3 to 5 change `forca` experts.
    ruido[(side, word, time)] = (layer, how many): a reading that varies by itself."""
    def __init__(self, job, parar):
        self.job, self.parar, self.vezes = job, parar, {}

    def fecha(self):
        pass

    def pede(self, cmd, **q):
        s, eu = srv.SES['s'], type(self)
        if self.parar.is_set():
            raise tabs.Parado()
        if not q['quais']:
            return {'palavras': [], 'total': 5}
        i, lado = q['quais'][0], q['nome']
        v = self.vezes[lado, i] = self.vezes.get((lado, i), 0) + 1
        ed = not s.igual('blk.3.attn_output.weight')
        eu.visto.append((lado, i, ed, bool(s.est['editados'])))
        if eu.falha == (lado, i):
            raise RuntimeError('the reader fell')
        E = [[[c * 10 + e, .1] for e in range(8)] for c in range(6)]
        def muda(c, n, base):
            for e in range(n):
                E[c][7 - e][0] = base + e
        if ed and i >= 2:
            for c in (3, 4, 5):
                muda(c, eu.forca, 200)
        if (lado, i, v) in eu.ruido:
            muda(*eu.ruido[lado, i, v], 300)
        return {'palavras': [{'i': i, 'p': f' p{i}', 'esp': None if i in eu.branco else E}], 'total': 5}


class Breakpoint(CompararBase):
    def setUp(self):
        super().setUp()
        LeitorEsp.visto, LeitorEsp.falha, LeitorEsp.forca, LeitorEsp.ruido, LeitorEsp.branco = [], None, 3, {}, ()
        p = patch.object(tabs, 'LeitorTrace', LeitorEsp)
        p.start()
        self.addCleanup(p.stop)
        self.edita('blk.3.attn_output.weight')
        self.antes, self.ed = bytes(self.s.mem.b), copy.deepcopy(self.s.est['editados'])
        tabs.BRK.update(rodando=False, erro='', res=None)

    def para(self):
        tabs.r_breakpoint(None, {'texto': 'oi?'})
        t0 = time.time()
        while tabs.BRK['rodando'] and time.time() - t0 < 20:
            time.sleep(.01)
        self.assertFalse(tabs.BRK['rodando'])
        self.limpo(self.antes, self.ed)                                    # in every case the edit comes back byte by byte
        return tabs.BRK

    def test_para_na_primeira_palavra_e_camada(self):
        r = self.para()
        self.assertEqual(r['erro'], '')
        x = r['res']['parou']
        self.assertEqual((x['i'], x['p'], [c['c'] for c in x['camadas']], r['res']['piso']), (2, ' p2', [3, 4, 5], 0))
        self.assertEqual({e for e, _ in x['camadas'][0]['com']} - {e for e, _ in x['camadas'][0]['sem']}, {200, 201, 202})
        self.assertEqual([v[:2] for v in LeitorEsp.visto if v[0] == 'sem'], [('sem', 0), ('sem', 1), ('sem', 2), ('sem', 2)])     # reads again and goes no further
        self.assertTrue(all(ed == (lado == 'com') and porta for lado, _, ed, porta in LeitorEsp.visto))
        self.assertEqual([p['p'] for p in r['res']['palavras']], [' p0', ' p1', ' p2'])

    def test_so_o_dono(self):
        falso = SimpleNamespace(SO_DONO=set(), SEM_TRAVA=set())
        with patch.object(tabs, 'trace_SRV', None):
            tabs.trace_ligar(falso)
        for r in ('trace_breakpoint', 'trace_comparar', 'trace_decidir'):     # they take the edit out of memory or keep the model busy
            self.assertLessEqual({r, r + '_parar'}, falso.SO_DONO & set(tabs.trace_rotas()))

    def test_sem_troca_nao_para(self):
        LeitorEsp.forca = 0
        r = self.para()
        self.assertEqual((r['erro'], r['res']['parou'], len(r['res']['palavras'])), ('', None, 5))

    def test_variacao_propria_nao_conta(self):
        LeitorEsp.forca, LeitorEsp.ruido = 1, {('com', 0, 2): (4, 1)}      # the model already changes 1 by itself: an edit that changes 1 does not stop it
        r = self.para()['res']
        self.assertEqual((r['parou'], r['piso']), (None, 1))
        LeitorEsp.forca = 2
        self.assertEqual(self.para()['res']['parou']['i'], 2)

    def test_mudanca_que_nao_se_repete(self):
        LeitorEsp.forca, LeitorEsp.ruido = 0, {('sem', 1, 1): (4, 2)}
        self.assertIsNone(self.para()['res']['parou'])

    def test_leitura_suja(self):
        LeitorEsp.ruido = {('com', 1, 2): (4, 8)}
        self.assertIn('bad reading', self.para()['erro'])
        LeitorEsp.ruido = {('sem', 1, 1): (1, 5), ('sem', 1, 2): (1, 5)}   # layer 1, before the tensor of layer 3
        r = self.para()
        self.assertIn('before the edited tensor', r['erro'])
        self.assertIsNone(r['res'])

    def test_palavra_sem_leitura(self):
        LeitorEsp.branco = (2,)
        r = self.para()['res']
        self.assertEqual((r['parou']['i'], [p['lida'] for p in r['palavras']]), (3, [True, True, False, True]))
        LeitorEsp.branco = (0, 1, 2, 3, 4)
        self.assertIn('another question', self.para()['erro'])

    def test_queda_e_parar_devolvem(self):
        for f in (('com', 1), ('sem', 0), ('sem', 2)):
            LeitorEsp.falha = f
            self.assertIn('fell', self.para()['erro'])
        LeitorEsp.falha = None
        with patch.object(tabs, '_cmp_original', side_effect=lambda s, p, f=tabs._cmp_original: (f(s, p), tabs.BRK_PARAR.set())):
            self.assertIn('Stopped', self.para()['erro'])


def _leitor_mod():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trace'))
    import leitor
    return leitor


class DecidirConta(unittest.TestCase):
    """A fake model made with the engine's reference arithmetic: what attention and experts wrote in each layer is known."""
    F, D, C, V, R = 4, 16, 6, 40, 5

    def setUp(self):
        self.lt = _leitor_mod()
        g, (F, D, C, V, R) = np.random.default_rng(3), (self.F, self.D, self.C, self.V, self.R)
        n = lambda *f, e=1.: g.standard_normal(f).astype(np.float32) * e
        self.P = {'token_embd.weight': n(V, D)}
        for c in range(C):
            for lado in ('attn', 'ffn'):
                self.P[f'blk.{c}.hc_{lado}_norm.weight'] = 1 + n(F * D, e=.1)
                self.P[f'blk.{c}.hc_{lado}_down_inject.weight'] = np.concatenate([n(R, F * D, e=50), n(4, F * D, e=.4)])      # as in Qwen4: inject at the end
        self.O, self.hc = n(V, D), (1 + n(F * D, e=.1), n(R, F * D, e=.2), n(F * D, R, e=.5))
        self.at, self.es = n(C, D, e=.6).astype(np.float64), n(C, D, e=.6).astype(np.float64)
        ts = {k: {'dims': list(v.shape[::-1]), 'n': v.size, 'x': v} for k, v in self.P.items()}
        L = self.L = object.__new__(self.lt.Leitor)
        L.F, L.D, L.C, L.arqs, L.tq = F, D, C, ['x.gguf'], None
        L.lente = SimpleNamespace(O=self.O, hc=self.hc, peca=lambda i: f'p{i}')
        for p in (patch.object(pv, 'ler_gguf', lambda a: ts), patch.object(pv, 'ler_disco', lambda t, a, k: t['x'].reshape(-1)[a:a + k])):
            p.start()
            self.addCleanup(p.stop)

    def anda(self, tok, extra=None):
        """The engine's arithmetic (reference.cpp): returns the state at the end of each layer and what each part added."""
        F, D, H, A, E = self.F, self.D, [], [], []
        x = np.tile(self.P['token_embd.weight'][tok].astype(np.float64), (F, 1))

        def peso(c, lado, x):
            y = (x / np.sqrt((x * x).mean(1, keepdims=True) + 1e-6)).reshape(-1) * self.P[f'blk.{c}.hc_{lado}_norm.weight']
            return 2 / (1 + np.exp(-(self.P[f'blk.{c}.hc_{lado}_down_inject.weight'][-4:] @ y) / 4))
        for c in range(self.C):
            if extra is not None and c == 1:
                x = x + extra
            a = peso(c, 'attn', x)[:, None] * self.at[c]
            x = x + a
            e = peso(c, 'ffn', x)[:, None] * self.es[c]
            x = x + e
            H.append(x), A.append(a), E.append(e)
        return np.array(H, np.float32).reshape(self.C, -1), np.array(A), np.array(E)

    def saida(self, x):
        """The score of each word through the whole output of the model."""
        N, A, B = self.hc
        x = np.asarray(x, np.float64).reshape(self.F, -1)
        y = (x / np.sqrt((x * x).mean(1, keepdims=True) + 1e-6)).reshape(-1) * N
        d = A @ y / 4
        return self.O @ (y / (1 + np.exp(-(B @ (d / (1 + np.exp(-d))))))).reshape(self.F, -1).mean(0)

    def test_soma_fecha_e_separa(self):
        for tok in range(8):
            H, A, E = self.anda(tok)
            z = self.saida(H[-1])
            alvo = int(z.argmax())
            r = self.L.quem(H, tok, alvo)
            o = np.sort(z)[::-1]
            self.assertAlmostEqual(r['vantagem'], o[0] - o[1], 2)
            self.assertEqual(r['rival'], f'p{np.argsort(-z)[1]}')
            self.assertAlmostEqual(r['entrada'] + sum(r['toda']), r['vantagem'], 1)
            self.assertNotIn(None, r['atencao'])
            I = np.concatenate([np.tile(self.P['token_embd.weight'][tok], self.F)[None], H[:-1]]).reshape(self.C, self.F, -1).astype(np.float64)
            m, ok = self.L.tq.separa(I, H.reshape(I.shape).astype(np.float64))
            real = H.reshape(I.shape) - E
            self.assertTrue(ok.all())
            self.assertLess(np.abs(m - real).max() / np.abs(real).max(), 1e-3)          # the middle found against the true one

    def test_parte_estranha_nao_e_separada(self):
        """If something that is neither attention nor experts entered the layer, it shows up whole instead of with an invented split."""
        H, _, _ = self.anda(3)
        H[4:] += np.random.default_rng(9).standard_normal(H.shape[1]).astype(np.float32)
        r = self.L.quem(H, 3, int(self.saida(H[-1]).argmax()))
        self.assertIsNone(r['atencao'][4])

    def test_sobra_pequena_ja_recusa(self):
        """On Qwen4 a 1% leftover already flipped the sign of the attention: almost right also counts as not separated."""
        H, _, _ = self.anda(3)
        z = np.random.default_rng(9).standard_normal(H.shape[1]).astype(np.float32)
        H[4:] += z * .02 * np.linalg.norm(H[4] - H[3]) / np.linalg.norm(z)
        r = self.L.quem(H, 3, int(self.saida(H[-1]).argmax()))
        self.assertIsNone(r['atencao'][4])
        self.assertIsNotNone(r['atencao'][3])

    def test_empurrao_bate_com_o_valor_verdadeiro(self):
        """The value of each part must be its effect on the lead, with the norm and the gate held still."""
        H, A, E = self.anda(2)
        z = self.saida(H[-1])
        alvo, rival = np.argsort(-z)[:2]
        r = self.L.quem(H, 2, int(alvo))
        N, Ad, B = self.hc
        x = H[-1].astype(np.float64).reshape(4, -1)
        n = np.sqrt((x * x).mean(1, keepdims=True) + 1e-6)
        d = Ad @ ((x / n).reshape(-1) * N) / 4
        porta = 1 / (1 + np.exp(-(B @ (d / (1 + np.exp(-d))))))
        parada = lambda p: float((self.O[alvo] - self.O[rival]) @ ((p / n).reshape(-1) * N * porta).reshape(4, -1).mean(0))
        for c in range(self.C):
            self.assertAlmostEqual(r['atencao'][c], parada(A[c]), 2)
            self.assertAlmostEqual(r['toda'][c] - r['atencao'][c], parada(E[c]), 2)

    def test_entrada_extra_nao_e_separada(self):
        self.L._partes().sem_entrada = {1}
        H, _, _ = self.anda(4, extra=np.random.default_rng(1).standard_normal((4, self.D)))
        r = self.L.quem(H, 4, int(self.saida(H[-1]).argmax()))
        self.assertIsNone(r['atencao'][1])
        self.assertAlmostEqual(r['entrada'] + sum(r['toda']), r['vantagem'], 1)

    def test_palavra_que_nao_era_a_primeira(self):
        H, _, _ = self.anda(5)
        z = self.saida(H[-1])
        r = self.L.quem(H, 5, int(np.argsort(-z)[3]))
        self.assertLess(r['vantagem'], 0)
        self.assertEqual(r['rival'], f'p{z.argmax()}')

    def test_entrada_errada_acusa(self):
        """With a broken output matrix the sum does not close and the reader refuses."""
        H, _, _ = self.anda(5)
        with patch.object(self.L.lente, 'O', self.O * np.nan), self.assertRaises(RuntimeError):
            self.L.quem(H, 5, 1)


class LeitorTraceLe(unittest.TestCase):
    """What trace/leitor.py adds to layer_reader.py, on a fake engine with 3 layers: the experts of each layer, the whole state and the words without a reading."""
    C, F, D = 3, 4, 2

    def setUp(self):
        lt, C = _leitor_mod(), self.C
        eu = self
        self.H = np.arange(C * self.F * self.D, dtype=np.float32).reshape(C, -1) + 1
        self.vez, self.suja, self.outra = 0, (), ()                              # readings with the experts of the next layer; answers with another word

        class Espia:
            exp, nucleos = [], 0

            def outro_nucleo(e):
                e.nucleos += 1

            def repete(e):
                v = eu.vez = eu.vez + 1
                e.exp = [(np.array([c * 10, c * 10 + 1 + (c == 1 and v in eu.suja)], '<i4'), np.array([.2, .6], '<f4')) for c in range(C)]
                return {'content': 'other' if v in eu.outra else 'b'}, C, [(c, 1, eu.H[c]) for c in range(C)]
        L = self.L = object.__new__(lt.Leitor)
        L.C, L.F, L.D, L.es, L.cam = C, self.F, self.D, Espia(), {}

        def caminho(l, q):                                                       # layer_reader's: two words, the second one could not be read
            c = l.cam[q['nome']] = {'n0': 5, 'tk': list(range(9))}
            l.meio(c, ['', '', '', '', 'b', 'c'], 4)
            l.meio(c, ['', '', '', '', 'b', 'c'], 5)
            return {'palavras': [{'i': 0, 'p': 'c'}, {'i': 1, 'p': 'd'}], 'total': 2}
        for p in (patch.object(layer_reader.Leitor, 'caminho', caminho), patch.object(layer_reader.Leitor, 'meio', lambda l, c, pe, j: self.H if j == 4 else None)):
            p.start()
            self.addCleanup(p.stop)

    def test_especialistas_so_contam_repetidos(self):
        self.suja, self.outra = (1,), (2,)
        a, b = self.L.caminho({'nome': 'com', 'especialistas': True})['palavras']
        self.assertEqual(a['esp'], [[[1, .6], [0, .2]], [[11, .6], [10, .2]], [[21, .6], [20, .2]]])
        self.assertIsNone(b['esp'])
        self.assertEqual(self.vez, 4)                                            # one torn, one of another word, two equal

    def test_especialistas_que_nunca_se_repetem(self):
        self.outra = range(1000)
        self.assertIsNone(self.L.caminho({'nome': 'com', 'especialistas': True})['palavras'][0]['esp'])
        self.assertEqual((self.vez, self.L.es.nucleos), (120, 10))

    def test_estado_inteiro_e_palavra_em_branco(self):
        g = os.path.join(tempfile.mkdtemp(), 'cache', 'x.npz')
        self.addCleanup(shutil.rmtree, os.path.dirname(os.path.dirname(g)))
        r = self.L.caminho({'nome': 'com', 'cheio': True, 'guarda': g})
        self.assertNotIn('esp', r['palavras'][0])
        with np.load(g) as z:
            self.assertTrue((z['cheio'][0] == self.H).all() and np.isnan(z['cheio'][1]).all())
        self.assertEqual(self.vez, 0)

    def test_decide(self):
        with patch.object(self.L, 'quem', lambda H, entra, alvo: (H.shape, entra, alvo), create=True):
            r = self.L.decide({'nome': 'quem'})
        self.assertEqual([w['quem'] for w in r['palavras']], [((3, 8), 4, 5), None])


class LeitorDecide:
    falha, n = None, 3

    def __init__(self, job, parar):
        self.parar = parar

    def pede(self, cmd, **q):
        k = q['quais'][0]
        if self.falha == k:
            raise RuntimeError('the reader fell')
        if self.parar.is_set():
            raise tabs.Parado()
        if k == 1:
            self.depois(self)
        return {'total': self.n, 'palavras': [{'i': k, 'p': f'w{k}', 'quem': None if k == 0 else {'vantagem': k}}]}

    depois = staticmethod(lambda eu: None)

    def fecha(self):
        pass


class Decidir(teste_unificacao_Base):
    def setUp(self):
        super().setUp()
        self.antes = bytes(self.s.mem.b)
        LeitorDecide.falha, LeitorDecide.depois = None, staticmethod(lambda eu: None)
        for p in (patch.object(tabs, 'trace_SRV', srv), patch.object(tabs, 'LeitorTrace', LeitorDecide),
                  patch.object(srv, '_pedir', lambda t, n: {'choices': [{'message': {'content': 'answer'}}]})):
            p.start()
            self.addCleanup(p.stop)
        tabs.DEC.update(rodando=False, erro='', res=None)

    def roda(self):
        tabs.r_decidir(None, {'texto': 'oi?'})
        t0 = time.time()
        while tabs.DEC['rodando'] and time.time() - t0 < 20:
            time.sleep(.01)
        self.assertFalse(tabs.DEC['rodando'])
        self.assertEqual(pv.ocupado(), '')
        self.assertEqual(bytes(self.s.mem.b), self.antes)                               # read-only: no weight changes
        return tabs.DEC

    def test_le_todas_as_palavras(self):
        d = self.roda()
        self.assertEqual((d['erro'], [w['p'] for w in d['res']['palavras']]), ('', ['w0', 'w1', 'w2']))

    def test_parar_guarda_o_que_ja_leu(self):
        LeitorDecide.depois = staticmethod(lambda eu: eu.parar.set())
        d = self.roda()
        self.assertEqual((d['erro'], len(d['res']['palavras'])), ('', 2))

    def test_falha_aparece(self):
        LeitorDecide.falha = 1
        self.assertIn('fell', self.roda()['erro'])

    def test_recusas(self):
        for t in ('', 'x' * 1501):
            with self.assertRaises(SystemExit):
                tabs.r_decidir(None, {'texto': t})
        self.s.est['editados'] = {'output.weight': 'teste'}
        with self.assertRaises(SystemExit):
            tabs.r_decidir(None, {'texto': 'oi'})
        self.s.est['editados'] = {}
        with pv.reserva('Outro'), self.assertRaises(SystemExit):
            tabs.r_decidir(None, {'texto': 'oi'})


class Animacao(unittest.TestCase):
    """A fake engine with 4 layers. The layers only show when it writes the word itself, and a draw among the top K with the seed ULTIMA gives the
    K-th. postos: word -> (rank computed here, rank in the engine)."""
    TXT, PEDACOS = '<s>Which color?</s>', ['<s>', 'Which', ' color', '?', '</s>']
    RESPOSTA = ['Light', ' blue', '.']

    def roda(self, postos=None, rasgada=0, sem_inicio=False):
        _leitor_mod()
        import trabalhador as tb
        import queue
        C, D, ditos, motor = 4, 8, [], {'pedidos': 0, 'espia': 0}
        postos = postos or {}
        estado = lambda texto: np.outer(np.arange(1, C + 1), np.random.default_rng(len(texto)).standard_normal(D)).astype(np.float32)

        def segue(c):                                      # the word the engine writes after a text
            motor['pedidos'] += 1
            t = c['prompt']
            if t.startswith(self.TXT):
                k = next(i for i in range(4) if t == self.TXT + ''.join(self.RESPOSTA[:i]))
                return self.RESPOSTA[k] if k < 3 else ''
            j = next(i for i in range(5) if t == ''.join(self.PEDACOS[:i]))
            p = self.PEDACOS[j]
            return p if 'top_k' not in c or c['seed'] == tb.ULTIMA and c['top_k'] == postos.get(p, (1, 1))[1] else 'other'

        def post(rota, c, t=60):
            if rota == '/apply-template':
                return {'prompt': self.TXT}
            if rota == '/tokenize':
                return {'tokens': next(list(range(i)) for i in range(6) if ''.join(self.PEDACOS[:i]) == c['content'])}
            w = segue(c)
            return {'content': w, 'stopped_eos': not w}

        class Lente:
            camadas, hc = C, None

            def __init__(eu, arq):
                pass

            def peca(eu, i):
                return self.PEDACOS[i]

            def posto(eu, h, alvo):
                return postos.get(self.PEDACOS[alvo], (1, 1))[0], .5

            def __call__(eu, h):
                return [['x', 1.]] * C, [1.] * C

        class Espia(tb.Espia):
            def __init__(eu, r, camadas):
                eu.D, eu.K, eu.C, eu.f, eu.nucleo, eu.p = D, 1, C, 1, 8, SimpleNamespace(pid=0)

            def uma(eu, linha, c):
                motor['espia'] += 1
                r = post('/completion', c)
                H = estado(c['prompt'] + (r['content'] if not linha else ''))
                if linha:
                    if sem_inicio and linha == 3:
                        return r, 0, []
                    return r, 2, [(0, 1, H[0]), (C - 1, 1, H[C - 1])]      # in a batch only the ends show
                eu.exp = [(np.array([k], '<i4'), np.array([1.], '<f4')) for k in range(C)]
                L = [(k, 1, H[k].copy()) for k in range(C)]
                if motor['espia'] <= rasgada:
                    L[2][2][:4] = 99                       # a copy taken in the middle of a write
                return r, C, L
        q = queue.Queue()
        q.put({'corrida': 1, 'texto': 'Which color?', 'max': 9})
        real = tb.diz

        def diz(ev, **k):
            ditos.append((ev, k))
            if ev == 'fim':
                q.put(None)
        with patch.multiple(tb, post=post, Lente=Lente, Espia=Espia, diz=diz, achar=lambda *a: {'dim': D, 'fluxos': 1}, partes=lambda: ['x.gguf'], conecta=lambda p: None), \
                patch.object(pv, 'achar_processo', lambda: (1, 'x.gguf', 0)), patch.object(os, 'sched_setaffinity', lambda *a: None, create=True):
            tb.principal(q)
        self.assertIsNot(real, diz)
        T = [k for ev, k in ditos if ev == 'tok']
        self.estados, self.ditos = estado, ditos
        return T, [k for ev, k in ditos if ev == 'erro'], next(k for ev, k in ditos if ev == 'fim'), motor

    def test_qwen4_le_pergunta_e_resposta(self):
        T, erros, fim, _ = self.roda()
        self.assertEqual([t['peca'] for t in T], self.PEDACOS[1:] + self.RESPOSTA)
        self.assertEqual([t['de'] for t in T], ['pergunta'] * 3 + ['inicio'] + ['resposta'] * 3)
        self.assertEqual((erros, fim['perdidos'], fim['por']), ([], 0, 'fim'))

    def test_palavra_rara_vem_depois_da_resposta(self):
        T, erros, fim, m = self.roda({'Which': (900, 2000), ' color': (500, 560), '?': (40, 43)})
        self.assertEqual([t['peca'] for t in T], ['?', '</s>'] + self.RESPOSTA + [' color'])      # the one too far away stays unread
        self.assertEqual((erros, fim['perdidos']), ([], 1))
        self.assertLess(m['pedidos'], 650)
        self.assertEqual([k['pecas'] for ev, k in self.ditos if ev == 'frase'], [['Which', ' color', '?']])      # the page gets the whole question
        self.assertEqual([(k['i'], k['k']) for ev, k in self.ditos if ev == 'lugar'], [(0, 2), (5, 1)])

    def test_simbolo_partido_nao_desloca_as_palavras(self):
        _leitor_mod()
        import trabalhador as tb
        t, r = 'hi \U0001f993 at home', '\ufffd'
        ini = tb.lugares(t, ['hi', ' ' + r, r, r, ' at', ' home'])
        self.assertEqual([t[a:b] for a, b in zip(ini, ini[1:])], ['hi', ' \U0001f993', '', '', ' at', ' home'])

    def test_acha_as_pecas_juntas_do_qwen4(self):
        _leitor_mod()
        import toque
        W = np.arange(12 * 3, dtype=np.float32).reshape(12, 3)
        T = object.__new__(toque.Toque)
        T.ts = {'blk.0.hc_attn_down_inject.weight': {'n': 36, 'dims': [3, 12]}}
        with patch.object(pv, 'ler_disco', lambda t, a, n: W.reshape(-1)[a:a + n]):
            self.assertTrue((T._m('blk.0.hc_attn_down.weight') == W[:8]).all())
            self.assertTrue((T._m('blk.0.hc_attn_inject.weight') == W[8:]).all())
            with self.assertRaises(KeyError):
                T._m('blk.0.attn_nada.weight')

    def test_sem_o_fim_da_pergunta_a_resposta_vem(self):
        T, erros, fim, _ = self.roda(sem_inicio=True)
        self.assertEqual([t['peca'] for t in T if t['de'] == 'resposta'], self.RESPOSTA)
        self.assertEqual(erros, [])
        self.assertEqual(fim['vistos'], 2)                 # the opening word of the answer does not check the reading of another word

    def test_leitura_rasgada_nao_passa(self):
        _leitor_mod()
        import trabalhador as tb
        h = np.random.default_rng(0).standard_normal(64).astype(np.float32)
        ruim, v = h.copy(), []
        ruim[:32] = 9
        self.assertEqual([tb.firme(v, ruim), tb.firme(v, h), tb.firme(v, h * 1.0001)], [False, False, True])
        T, _, fim, _ = self.roda(rasgada=9)
        self.assertEqual((len(T), fim['perdidos']), (7, 0))

    def test_posto_bate_com_a_conta_da_lente(self):
        _leitor_mod()
        import trabalhador as tb
        g = np.random.default_rng(5)
        L = object.__new__(tb.Lente)
        L.O, L.hc = g.standard_normal((50, 8)).astype(np.float32), tuple(x.astype(np.float32) for x in (1 + .1 * g.standard_normal(32), g.standard_normal((3, 32)), g.standard_normal((32, 3))))
        L.peca = lambda i: int(i)
        h = g.standard_normal(32).astype(np.float32)
        self.assertEqual(L.posto(h, L(h[None])[0][-1][0]), (1, 1.))
        P = sorted(L.posto(h, i)[0] for i in range(50))
        self.assertEqual(P, list(range(1, 51)))
        n, c = L.posto(h, next(i for i in range(50) if L.posto(h, i)[0] == 4))
        self.assertTrue(0 < c < 1 / 3)


class Nuvens(teste_unificacao_Base):
    """The clouds of the comparison page: drawn from the file, served as drawn, and only for the loaded model."""
    def setUp(self):
        super().setUp()
        _leitor_mod()
        import preparar
        import toque
        self.pr, self.tq = preparar, toque
        self.W = np.random.default_rng(0).normal(size=(600, 40)).astype('<f4')
        self.W[:, 5] *= 6
        self.W[7] *= 30
        arq = os.path.join(self.pasta, 'm.gguf')
        self.W.tofile(arq)
        self.t = {'dims': [40, 600], 'tipo': 'F32', 'arq': arq, 'pos': 0, 'bytes': self.W.nbytes, 'n': self.W.size}
        os.makedirs(self.pasta + '/trace/nuvens')
        for p in (patch.object(tabs, 'trace_AQUI', self.pasta + '/trace'), patch.object(pv, 'achar_processo', lambda: (1, arq, '1')), patch.object(pv, 'arquivos_do_modelo', lambda p, m: [arq]),
                  patch.object(pv, 'ler_gguf', lambda a: {'blk.0.attn_output.weight': self.t, 'blk.0.attn_norm.weight': dict(self.t, dims=[40]), 'output.weight': self.t}),
                  patch.dict(tabs._TS, arqs=None, t={}), patch.dict(tabs.PREP, modelo=None, erro='')):
            p.start()
            self.addCleanup(p.stop)

    def test_desenha_e_serve(self):
        n = 'blk.0.attn_output.weight'
        self.assertEqual(list(tabs._trace_desenhaveis()), [n])
        self.recusa(lambda: tabs.r_nuvem(None, {'t': n}), 'not been drawn')
        self.pr.um(n)
        P = np.frombuffer(tabs.base64.b64decode(tabs.r_nuvem(None, {'t': n})['dados']), '<i2').reshape(-1, 3)
        self.assertEqual((len(P), np.abs(P[7]).max()), (600, 32767))                    # one point per row; the far one stays on the edge
        borda = np.flatnonzero(np.abs(P).max(1) == 32767)
        self.assertLess(len(borda), 6)
        U = np.linalg.svd(self.W - self.W.mean(0), full_matrices=False)
        real = (U[0] * U[1])[:, :3]
        for k in range(3):
            self.assertGreater(abs(np.corrcoef(np.delete(real[:, k], borda), np.delete(P[:, k], borda))[0, 1]), .8)
        self.recusa(lambda: tabs.r_nuvem(None, {'t': 'output.weight'}), 'unknown tensor')

    def test_preparo_sobe_uma_vez_e_comeca_pela_peca_da_tela(self):
        feitos = []
        def roda(cmd, **k):
            feitos.append(cmd[0])
            return SimpleNamespace(returncode=1 if cmd[0] == 'systemctl' else 0)
        with patch.object(tabs.subprocess, 'run', roda):
            r = tabs.r_preparo(None, {'fam': 'attn_output'})
            self.assertEqual((r['prontos'], r['total'], r['familias'], r['erro']), (0, 1, {'attn_output': [[0, 'blk.0.attn_output.weight', False]]}, ''))
            self.assertEqual(self.pr.agora() if self.pr.AQUI == tabs.trace_AQUI else self.le(self.pasta + '/trace/preparo.json')['fam'], 'attn_output')
            self.assertIn('Could not', tabs.r_preparo(None, {})['erro'])                 # it ended without drawing anything: it is not started again
            self.assertEqual(feitos.count('systemd-run'), 1)

    def test_peca_sem_desenho_espera(self):
        T = object.__new__(self.tq.Toque)
        T.C, T.fam, T.ts = 1, None, {'blk.0.attn_output.weight': self.t}
        with self.assertRaises(self.tq.SemNuvem):
            T.escolhe('attn_output')
        self.assertIsNone(T.fam)

    def test_so_o_modelo_carregado(self):
        self.recusa(lambda: tabs.trace_r_perguntar(None, {'texto': 'hi', 'modelo': 'other.gguf'}), 'Only the loaded model')
        self.assertEqual(pv.ocupado(), '')
        with patch.object(pv, 'info_motor', lambda p: ('llama', 8080)):
            r = tabs.r_modelos(None, {})
        self.assertEqual((r['modelos'], 'Gufo' in r['erro']), ([], True))


GRUPOS = {
    'regras': ({'ModeloFalso': ModeloFalso, 'Testes': Testes}, dict()),
    'unificacao': ({'Memoria': Memoria, 'Sessao': teste_unificacao_Sessao, 'Base': teste_unificacao_Base, 'Passo1': Passo1, 'Passo2': Passo2, 'Passo3': Passo3, 'Passo4': Passo4, 'Ligar': Ligar, 'load_tests': load_tests}, dict(warnings='ignore')),
    'partial_load': ({'Motor': Motor, 'Sessao': teste_partial_load_Sessao, 'Base': teste_partial_load_Base, 'Camadas': Camadas, 'Especialistas': Especialistas, 'CamadasFalhas': CamadasFalhas, 'Esqueleto': Esqueleto, 'Servidor': Servidor}, dict(warnings='ignore')),
    'debugger': ({'Debugger': Debugger}, dict(warnings='ignore')),
    'trace': ({'Comparar': Comparar, 'Breakpoint': Breakpoint, 'DecidirConta': DecidirConta, 'LeitorTraceLe': LeitorTraceLe, 'Decidir': Decidir, 'Animacao': Animacao, 'Nuvens': Nuvens}, dict(warnings='ignore')),
    'pulse': ({'PulseMap': PulseMap, 'PulseCase': PulseCase, 'PulseRun': PulseRun, 'PulseServer': PulseServer}, dict(warnings='ignore')),
}


class VerificarRestauracao(teste_unificacao_Base):
    """The three results are independent, and missing evidence never counts as a pass."""
    SSM = 'blk.0.ssm_out.weight'

    def setUp(self):
        super().setUp()
        for p in (patch.object(srv, 'RESTAURO', self.pasta + '/restore_check'), patch.object(srv, '_restauro_carga', lambda: (self.s.pid, self.s.inicio))):
            p.start()
            self.addCleanup(p.stop)

    def ve(self):
        antes = bytes(self.s.mem.b)
        r = srv.executa('restauro_verificar', {})
        self.assertEqual(bytes(self.s.mem.b), antes)                                                    # read only
        self.assertIsNone(pv.DONO)
        return r

    def tres(self, r):
        return tuple(r[k]['veredito'] for k in ('pesos', 'saida', 'estado'))

    def edita(self, t=T, v=3):
        srv.executa('op', {'t': t, 'op': 'escala', 'v': v, 'alcance': 'tensor'})

    def test_referencia_recusa_tensor_tocado_ilegivel(self):
        self.edita()
        srv.executa('restaurar', {'t': 'tudo'})
        with patch.object(pv, 'difere', side_effect=OSError('unreadable')), patch.object(srv, '_restauro_mede', return_value=[]) as medir:
            self.recusa(lambda: srv.executa('restauro_referencia', {}), 'could not be checked', 'was not saved')
            medir.assert_not_called()
        self.assertFalse(os.path.exists(srv.RESTAURO))

    def test_coluna_fora_da_linha_nao_grava(self):
        """A column past the end of the row is another row's number: it is refused, and nothing is written or claimed."""
        largura, antes = self.s.tensores[T]['dims'][0], bytes(self.s.mem.b)
        for coluna in (-1, largura):
            self.recusa(lambda: srv.executa('por', {'t': T, 'linha': 1, 'coluna': coluna, 'valor': 3}), f'column ranges from 0 to {largura - 1}')
            self.assertEqual((bytes(self.s.mem.b), self.s.est['editados']), (antes, {}))
        srv.executa('por', {'t': T, 'linha': 1, 'coluna': largura - 1, 'valor': 3})
        self.assertNotEqual(bytes(self.s.mem.b), antes)

    def test_sem_edicao_e_sem_referencia_nao_aprova(self):
        r = self.ve()
        self.assertEqual(self.tres(r), ('sem evidencia', 'sem evidencia', 'falhou' if not os.path.exists(self.s.arq_estado) else 'ok'))
        self.assertEqual(r['saida']['motivo'], 'sem referencia')

    def test_editado_falha_nos_tres_e_restaurado_passa_nos_tres(self):
        g = srv.executa('restauro_referencia', {})
        self.assertEqual((g['perguntas'], g['estaveis']), (4, 4))
        self.edita()
        r = self.ve()
        self.assertEqual(self.tres(r), ('falhou', 'falhou', 'falhou'))
        self.assertEqual(r['pesos']['diferentes'][0]['tensor'], T)
        srv.executa('restaurar', {'t': 'tudo'})
        r = self.ve()
        self.assertEqual(self.tres(r), ('ok', 'ok', 'ok'))
        self.assertEqual((r['pesos']['iguais'], r['pesos']['conferidos'], r['saida']['mesma_carga']), (1, 1, True))

    def test_conceito_antigo_salvo_so_reprova_o_estado(self):
        srv.executa('restauro_referencia', {})
        self.edita()
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.est['conceitos'] = {'praca': 0.5}
        self.s.salvar()
        r = self.ve()
        self.assertEqual(self.tres(r), ('ok', 'ok', 'falhou'))
        self.assertEqual(r['estado']['sobras'], {'conceitos': ['praca']})

    def test_disco_e_memoria_discordam(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.est['conceitos'] = {'c': 0.5}                                                           # in memory, never saved
        r = self.ve()
        self.assertEqual((r['estado']['veredito'], r['estado']['motivo'], r['estado']['difere']), ('falhou', 'memoria e disco', ['conceitos']))

    def test_estado_ilegivel(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        open(self.s.arq_estado, 'w').write('{"ini')
        self.assertEqual(self.ve()['estado']['motivo'], 'ilegivel')

    def test_byte_trocado_depois_de_restaurar(self):
        srv.executa('restauro_referencia', {})
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.mem.b[self.s.ende[self.SSM]] ^= 1                                                       # the edited mark does not see this
        r = self.ve()
        self.assertEqual(self.tres(r), ('falhou', 'ok', 'ok'))                                          # this tensor plays no part in the fake model
        self.assertEqual(r['pesos']['diferentes'], [{'tensor': self.SSM, 'bytes': 1}])

    def test_tensor_que_nao_deu_para_ler_nao_passa(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        with patch.object(pv, 'difere', side_effect=OSError('sumiu')):
            r = self.ve()
        self.assertEqual((r['pesos']['veredito'], len(r['pesos']['nao_lidos'])), ('sem evidencia', 1))

    def test_a_lista_dos_editados_sobrevive_a_reabertura(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.est = self.le(self.s.arq_estado)
        r = self.ve()
        self.assertEqual((r['pesos']['veredito'], r['pesos']['iguais'], r['estado']['veredito']), ('ok', 1, 'ok'))

    def test_referencia_so_com_o_original(self):
        self.edita()
        self.recusa(lambda: srv.executa('restauro_referencia', {}), 'original model')
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.mem.b[0] ^= 1
        self.recusa(lambda: srv.executa('restauro_referencia', {}), 'was not saved')
        self.assertFalse(os.path.exists(srv.RESTAURO))
        self.assertIsNone(pv.DONO)

    def test_pergunta_que_nao_se_repete_fica_fora(self):
        srv.executa('restauro_referencia', {})
        arq = glob.glob(srv.RESTAURO + '/*.json')[0]
        d = self.le(arq)
        d['r2'][0]['texto'] = 'outra'
        self.poe(arq, d)
        s = self.ve()['saida']
        self.assertEqual((s['veredito'], [c['resultado'] for c in s['casos']]), ('ok', ['instavel', 'igual', 'igual', 'igual']))
        for x in d['r2']:
            x['texto'] = 'outra'
        self.poe(arq, d)
        s = self.ve()['saida']
        self.assertEqual((s['veredito'], s['motivo']), ('sem evidencia', 'instavel'))

    def test_so_as_chances_mudaram(self):
        a = [{'texto': 'x', 'chances': [['x', -.1]]}]
        r = srv._restauro_compara({'perguntas': ['p'], 'r1': a, 'r2': a}, [{'texto': 'x', 'chances': [['x', -.2]]}])
        self.assertEqual((r['veredito'], r['casos'][0]['resultado']), ('falhou', 'chances'))

    def test_referencia_de_outro_arquivo_nao_serve(self):
        srv.executa('restauro_referencia', {})
        os.utime(self.s.modelo, (1, 1))
        self.assertEqual(self.ve()['saida']['motivo'], 'referencia de outro arquivo')

    def test_motor_fora_nao_derruba_os_outros(self):
        srv.executa('restauro_referencia', {})
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        with patch.object(measurements, 'pedir', side_effect=OSError('recusou')):
            r = self.ve()
        self.assertEqual((self.tres(r), r['saida']['motivo']), (('ok', 'sem evidencia', 'ok'), 'motor'))

    def test_ocupado_recusa_e_edicao_nao_entra_no_meio(self):
        f = pv.pegar('Poda', 'medida')
        self.recusa(lambda: srv.executa('restauro_verificar', {}), 'Poda')
        pv.soltar(f)
        visto = []

        def espia(texto, n):
            visto.append(self.recusa(lambda: self.edita(self.SSM), 'Restore check'))
            return self.pedir(texto, n)
        with patch.object(measurements, 'pedir', espia):
            srv.executa('restauro_referencia', {})
        self.assertEqual(len(visto), 8)

    def test_edicao_persistente_vira_aviso(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.poe(tabs.persistent_edits_ARQ, {'ligada': True, 'itens': {'a': 1, 'b': 0}, 'carga': None})
        e = self.ve()['estado']
        self.assertEqual((e['veredito'], e['fixas']), ('ok', ['a']))

    def test_restaurar_tudo_parado_no_meio_guarda_o_conceito(self):
        self.edita(self.SSM)
        self.edita('blk.3.attn_output.weight')
        self.s.est['conceitos'] = {'c': 0.5}
        self.s.salvar()
        de_verdade, vez = pv.posse_restaurar, []

        def quebra(s, n):
            vez.append(n)
            if len(vez) == 2:
                pv.fim('stopped')
            de_verdade(s, n)
        with patch.object(pv, 'posse_restaurar', quebra):
            self.recusa(lambda: srv.executa('restaurar', {'t': 'tudo'}), 'stopped')
        d = self.le(self.s.arq_estado)
        self.assertEqual((d.get('conceitos'), len(d['editados'])), ({'c': 0.5}, 1))
        srv.executa('restaurar', {'t': 'tudo'})
        d = self.le(self.s.arq_estado)
        self.assertEqual((d.get('conceitos'), d['editados'], d['posse'], self.s.igual()), (None, {}, {}, True))


GRUPOS['restore_check'] = ({'Base': teste_unificacao_Base, 'VerificarRestauracao': VerificarRestauracao}, dict(warnings='ignore'))


# ===== tabs added on Dec 27 =====
class Inspecao(unittest.TestCase):
    """Model inspection: each part comes from the GGUF header; the word number is the one it has in the model."""
    CRUAS = ['download', 'Ġdownload', 'Ċ', '\\', 'n', 'âĢ', '<|fim|>', '12', '1', '/Download', '[sobra]', '</think>']
    TIPOS = [1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 5, 4]

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.gg = self.gguf('m.gguf', 'gpt2', self.CRUAS, self.TIPOS)
        self.ms = [{'id': self.gg, 'nome': 'm', 'gb': .1, 'tam': 5}]
        falso = types.SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set(), model_tabs=types.SimpleNamespace(_modelos=lambda: self.ms, _especialistas=lambda a: self.esp, _lidas=lambda: self.lidas))
        self.esp, self.lidas = 0, {}
        for p in (patch.object(tabs, 'model_inspection_SRV', falso), patch.object(tabs, 'model_inspection_PASTA', os.path.join(self.dir, 'v')), patch.object(pv, 'fim', teste_unificacao_Base.fim),
                  patch.dict(tabs.INSP_LISTA, chave=None, itens=[]), patch.dict(tabs.model_inspection_JOB, rodando=False, feitos=0, erros=[], parou=False, proc=None)):
            p.start()
            self.addCleanup(p.stop)

    def gguf(self, nome, modelo, cruas, tipos=None, a=None, b=None, embd=None):
        from gguf import GGMLQuantizationType, GGUFWriter, quants as gguf_quants
        arq = os.path.join(self.dir, nome)
        w = GGUFWriter(arq, 'llama')
        w.add_tokenizer_model(modelo)
        w.add_token_list(cruas)
        if tipos:
            w.add_token_types(tipos)
            w.add_token_merges(['d o', 'Ġ do', 'Ċ Ċ'])
            w.add_eos_token_id(6)
            w.add_uint32('llama.ple.image_token_id', 4)
            w.add_chat_template('{% if x %}\n<b>{{ x }}</b>')
        w.add_block_count(3)
        w.add_array('llama.camadas', [1, 2, 3])
        w.add_float32('llama.sem_numero', float('nan'))
        w.add_tensor('blk.0.a.weight', np.zeros((4, 64), np.float32) if a is None else a)
        w.add_tensor('blk.0.b.weight', gguf_quants.quantize(np.zeros((4, 64), np.float32) if b is None else b, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
        if embd is not None:
            w.add_tensor('token_embd.weight', embd)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return arq

    def extrai(self, arq=None, nome='m'):
        with contextlib.redirect_stdout(io.StringIO()) as s:
            tabs._insp_extrai(arq or self.gg, nome)
        x = json.loads(s.getvalue())
        tabs._insp_grava(tabs._insp_arq(nome, 'index'), json.dumps(dict(x, tam=5, seg=1, quando='')))
        return x['palavras']

    def numeros(self, **q):
        return [x[0] for x in tabs.model_inspection_r_lista(None, {'modelo': 'm', 'parte': 'vocabulario', **q})['itens']]

    def test_numero_forma_crua_legivel_e_tipo(self):
        self.assertEqual(self.extrai(), len(self.CRUAS))
        v = json.load(open(os.path.join(self.dir, 'v', 'm', 'vocabulary.json'), encoding='utf-8'))
        self.assertEqual([p[0] for p in v], list(range(len(self.CRUAS))))
        self.assertEqual([p[1] for p in v], self.CRUAS)
        self.assertEqual([p[2] for p in v][:5], ['download', ' download', '\n', '\\', 'n'])
        self.assertEqual((v[6][3], v[10][3], v[0][3]), ('controle', 'sem uso', 'normal'))

    def test_texto_para_abrir_fora(self):
        self.extrai()
        linhas = open(os.path.join(self.dir, 'v', 'm', 'vocabulary.tsv'), encoding='utf-8').read().split('\n')
        self.assertEqual(linhas[:4], ['0\tdownload\tnormal', '1\t␣download\tnormal', '2\t\\n\tnormal', '3\t\\\\\tnormal'])
        self.assertEqual(len(linhas) - 1, len(self.CRUAS))
        self.assertEqual(tabs._insp_visivel('a\u200bb\t'), 'a\\u{200B}b\\t')

    def test_tokenizador_sem_tabela_de_bytes_e_sem_tipos(self):
        self.assertEqual(self.extrai(self.gguf('s.gguf', 'llama', ['▁ola', '<0x0A>', 'Ġ']), 's'), 3)
        v = json.load(open(os.path.join(self.dir, 'v', 's', 'vocabulary.json'), encoding='utf-8'))
        self.assertEqual([p[2:] for p in v], [[' ola', ''], ['\n', ''], ['Ġ', '']])

    def test_busca(self):
        self.extrai()
        self.assertEqual(self.numeros(busca='download'), [0, 1, 9])
        self.assertEqual(self.numeros(busca='␣download'), [1])
        self.assertEqual(self.numeros(busca='1'), [1, 7, 8])              # number 1 first, then the ones with 1 in the text
        self.assertEqual(self.numeros(busca='9'), [9])
        self.assertEqual(self.numeros(busca='nada disso'), [])

    def test_paginas(self):
        self.extrai()
        with patch.object(tabs, 'POR_PAGINA', 4):
            self.assertEqual(self.numeros(pagina=2), [4, 5, 6, 7])
            r = tabs.model_inspection_r_lista(None, {'modelo': 'm', 'parte': 'vocabulario', 'pagina': 99})
        self.assertEqual((r['pagina'], r['paginas'], r['total'], [x[0] for x in r['itens']]), (3, 3, 12, [8, 9, 10, 11]))

    def parte(self, p, nome='m'):
        return tabs.model_inspection_r_parte(None, {'modelo': nome, 'parte': p})['dados']

    def test_ficha_na_ordem_do_arquivo(self):
        self.extrai()
        d = self.parte('ficha')
        c = {x['chave']: x for x in d['chaves']}
        from gguf import GGUFReader
        self.assertEqual(list(c), list(GGUFReader(self.gg).fields))
        self.assertEqual((c['llama.block_count']['valor'], c['llama.camadas']['valor'], c['llama.sem_numero']['valor']), (3, [1, 2, 3], 'nan'))
        self.assertEqual((c['tokenizer.chat_template']['letras'], 'valor' in c['tokenizer.chat_template']), (len('{% if x %}\n<b>{{ x }}</b>'), False))
        with patch.object(tabs, 'LISTA_CURTA', 2):
            self.extrai()
            c = {x['chave']: x for x in self.parte('ficha')['chaves']}
        self.assertEqual((c['llama.camadas']['itens'], 'valor' in c['llama.camadas']), (3, False))
        self.assertEqual(dict(d['resumo']), {'Arquitetura': 'llama', 'Camadas': 3})

    def test_conversa_inteira_sem_executar(self):
        self.extrai()
        self.assertEqual(self.parte('conversa'), {'tokenizer.chat_template': '{% if x %}\n<b>{{ x }}</b>'})

    def test_palavras_especiais_e_papel(self):
        self.extrai()
        self.assertEqual([(p[0], p[3], p[4]) for p in self.parte('especiais')],
                         [(4, 'normal', ['llama.ple.image_token_id']), (6, 'controle', ['fim da resposta']), (11, 'acrescentada', ['pensamento: fecha'])])

    def test_juncoes_na_ordem(self):
        self.extrai()
        r = tabs.model_inspection_r_lista(None, {'modelo': 'm', 'parte': 'juncoes'})
        self.assertEqual([x[:4] for x in r['itens']], [[0, 'd', 'o', 'do'], [1, ' ', 'do', ' do'], [2, '\n', '\n', '\n\n']])
        self.assertEqual([x[0] for x in tabs.model_inspection_r_lista(None, {'modelo': 'm', 'parte': 'juncoes', 'busca': 'do'})['itens']], [0, 1])

    def test_tipo_que_a_biblioteca_nao_conhece(self):
        with patch.object(tabs.pv, 'ler_gguf', lambda a: {'x': {'dims': [64], 'tipo': '42', 'bytes': 18, 'n': 64}, 'y': {'dims': [1], 'tipo': '99', 'bytes': 4, 'n': 1}}):
            d = tabs._insp_tensores(self.gg)
        self.assertEqual([x[0] for x in d['tipos']], ['Q2_0', '99'])

    def test_tensores_com_formato_real(self):
        self.extrai()
        d = self.parte('tensores')
        self.assertEqual(d['tensores'], [['blk.0.a.weight', [64, 4], 'F32', 1024], ['blk.0.b.weight', [64, 4], 'Q8_0', 272]])
        self.assertEqual(d['tipos'], [['F32', 1, 256, 1024], ['Q8_0', 1, 256, 272]])

    def roda(self, funcao, *args):
        with contextlib.redirect_stdout(io.StringIO()) as s:
            getattr(tabs, funcao)(*args)
        return s.getvalue().strip().split('\n')[-1]

    def test_vizinhas_pelo_cosseno(self):
        X = np.random.default_rng(3).standard_normal((len(self.CRUAS), 32)).astype(np.float32)
        X[5] = 7 * X[1]                                 # mesma direcao, outro tamanho
        X[8] = 0
        arq = self.gguf('v.gguf', 'gpt2', self.CRUAS, self.TIPOS, embd=X)
        Y = X / np.maximum(np.linalg.norm(X, axis=1), 1e-12)[:, None]
        certo = [int(i) for i in np.argsort(-(Y @ Y[1]), kind='stable') if i != 1]
        with patch.object(tabs, '_insp_pedacos', lambda n, d: ((i, min(n, i + 5)) for i in range(0, n, 5))):
            r = json.loads(self.roda('_insp_vizinhos', arq, '1'))
        self.assertEqual([n for n, _ in r['itens']], certo)
        self.assertEqual(r['itens'][0], [5, 1.0])
        with self.assertRaises(SystemExit):
            tabs._insp_vizinhos(self.gg, '1')            # without token_embd

    def test_palavra_por_numero_ou_texto_exato(self):
        self.extrai()
        self.assertEqual([tabs._insp_palavra('m', t)[0] for t in ('1', 'download', '␣download', ' download', '\\n', '9')], [1, 0, 1, 1, 2, 9])
        for t in ('', 'down', '999'):
            self.assertRaises(SystemExit, tabs._insp_palavra, 'm', t)

    def test_comparar(self):
        rng = np.random.default_rng(5)
        a, b = (rng.standard_normal((4, 64)).astype(np.float32) for _ in range(2))
        um = self.gguf('um.gguf', 'gpt2', self.CRUAS, self.TIPOS, a=a, b=b)
        dois = self.gguf('dois.gguf', 'gpt2', self.CRUAS[:-1] + ['x'], self.TIPOS, a=a * 1.5, b=b, embd=a)
        saida = os.path.join(self.dir, 'c.json')
        self.roda('_insp_compara', um, um, saida)
        self.assertEqual([x[1:3] for x in json.load(open(saida))['itens']], [['igual', 0.0]] * 2)
        self.roda('_insp_compara', um, dois, saida)
        r = {x[0]: x for x in json.load(open(saida))['itens']}
        self.assertEqual(r['blk.0.a.weight'][1], 'diferente')
        self.assertAlmostEqual(r['blk.0.a.weight'][2], 50, places=3)
        self.assertEqual((r['blk.0.b.weight'][1], r['token_embd.weight'][1:]), ('igual', ['só no segundo', None, '', 'F32']))
        self.ms = [{'id': um, 'nome': 'um', 'gb': 1, 'tam': 5}, {'id': dois, 'nome': 'dois', 'gb': 1, 'tam': 5}]
        self.extrai(um, 'um'), self.extrai(dois, 'dois')
        q = {'modelo': 'um', 'outro': 'dois'}
        self.assertEqual(tabs.model_inspection_r_comparacao(None, q), {'falta': True})
        tabs._insp_grava(os.path.join(self.dir, 'v', 'um', 'compare', 'dois.json'), json.dumps(dict(json.load(open(saida)), tams=[5, 5])))
        r = tabs.model_inspection_r_comparacao(None, q)
        self.assertEqual((r['itens'][0][0], r['resumo']['igual'], r['resumo']['diferente'], r['resumo']['só no segundo']), ('blk.0.a.weight', 1, 1, 1))
        self.assertEqual((r['conversa'], r['palavras']['total'], r['palavras']['itens'][0][0]), ('', 1, 11))
        self.assertEqual([x[0] for x in r['ficha']], ['GGUF.tensor_count', 'tokenizer.ggml.tokens'])
        self.assertEqual(r['juncoes'], 0)

    def test_comparar_tipo_que_nao_abre(self):
        t = lambda arq, tipo, dims: {'arq': arq, 'pos': 0, 'dims': dims, 'n': 64, 'tipo': tipo, 'bytes': 18}
        arqs = []
        for k in b'ab':
            arqs.append(os.path.join(self.dir, chr(k)))
            open(arqs[-1], 'wb').write(bytes([k]) * 300)
        x, y = arqs
        self.assertEqual(tabs._insp_diferenca(t(x, 'Q2_0', [64]), t(y, 'Q2_0', [64])), ['não leio este tipo', None])
        self.assertEqual(tabs._insp_diferenca(t(x, 'Q2_0', [64]), t(x, 'Q2_0', [64])), ['igual', 0.0])
        self.assertEqual(tabs._insp_diferenca(t(x, 'F32', [64]), t(y, 'F32', [32, 2])), ['formato diferente', None])

    def test_o_que_cada_especialista_escreve(self):
        self.extrai()
        pede = lambda **q: tabs.model_inspection_r_especialistas(None, {'modelo': 'm', **q})
        self.assertEqual(pede(), {'falta': 'especialistas'})
        self.esp = 2
        self.assertEqual(pede(), {'falta': 'leitura'})
        pasta = os.path.join(self.dir, 'lida')
        os.makedirs(pasta)
        pos, neg = np.full((2, 3, 20), 3), np.full((2, 3, 20), 4)
        pos[1, 2, 11], neg[0, 0, 0], neg[0, 1, 12] = 6, 6, 6      # the 13th on one side falls outside the cut
        np.savez(os.path.join(pasta, 'lexico_07.npz'), pos=pos, neg=neg)
        np.savez(os.path.join(pasta, 'roteador.npz'), camadas=np.array([7]), viz=np.array([[1, 0]]), cos=np.array([[.5, .5]]))
        self.lidas = {os.path.realpath(self.gg): (pasta, {'camadas': [7]})}
        r = pede(camada=7, direcao=3)
        self.assertEqual((r['itens'][1][0], r['itens'][1][1][11], r['itens'][1][3]), (1, [6, '<|fim|>', '<|fim|>'], [0, .5]))
        self.assertEqual(tabs.model_inspection_r_escrevem(None, {'modelo': 'm', 'palavra': '6'})['itens'], [[7, 0, 1, 'B', 1], [7, 1, 3, 'A', 12]])
        for q in ({'camada': 8}, {'direcao': 4}, {'camada': 'x'}):
            self.assertRaises(SystemExit, pede, **q)

    def test_extrai_com_tipo_de_peso_desconhecido(self):
        nome = b'blk.0.a.weight'
        b = bytearray(open(self.gg, 'rb').read())
        k = b.index(nome) + len(nome) + 4 + 16           # after the name: how many dimensions and the two dimensions
        self.assertEqual(int.from_bytes(b[k:k + 4], 'little'), 0)
        b[k:k + 4] = (42).to_bytes(4, 'little')
        open(self.gg, 'wb').write(b)
        self.assertEqual(self.extrai(), len(self.CRUAS))
        self.assertEqual([x[2] for x in self.parte('tensores')['tensores']], ['Q2_0', 'Q8_0'])

    def test_medidas_so_mostra_o_que_ja_existe(self):
        self.extrai()
        forma = os.path.join(self.dir, 'a.npz')
        mt = tabs.model_inspection_SRV.model_tabs
        mt.__dict__.update(_serve=lambda t: len(t['dims']) == 2, _weight_shapes_arq=lambda t: forma if t['tipo'] == 'F32' else forma + 'x', _perfis=dict, _FILHOS={},
                           _andamento=lambda: {'rodando': False})
        pede = lambda: tabs.model_inspection_r_medidas(None, {'modelo': 'm'})
        with patch.object(tabs, '_insp_varredura', lambda m: {'blk.0.b.weight': -7.5}):
            self.assertEqual((pede()['medidas'], pede()['total'], len(pede()['matrizes'])), (0, 2, 1))
            np.savez(forma, el=np.array([.5, .5, 0]), aq=np.log([1, 2, 3, 4, 8]))
            r = pede()
        self.assertEqual((r['medidas'], r['rodando'], r['especialistas']), (1, False, False))
        self.assertEqual(r['matrizes'], [{'nome': 'blk.0.b.weight', 'fora': -7.5}, {'nome': 'blk.0.a.weight', 'fora': None, 'direcoes': 2.0, 'de': 4, 'primeira': 50.0, 'extremo': 8.0}])

    def test_uma_leitura_por_vez(self):
        tabs._insp_pega('extrair', 'm', 1)
        self.assertRaises(SystemExit, tabs._insp_pega, 'comparar', 'm', 0)

    def test_so_modelo_da_lista(self):
        for nome in ('', '../m', self.gg, 'outro'):
            self.assertRaises(SystemExit, tabs.model_inspection_r_extrair, None, {'modelo': nome})
            self.assertRaises(SystemExit, tabs.model_inspection_r_lista, None, {'modelo': nome, 'parte': 'vocabulario'})
            self.assertRaises(SystemExit, tabs.model_inspection_r_parte, None, {'modelo': nome, 'parte': 'ficha'})
        self.extrai()
        for parte in (None, '', '../index', 'card'):
            self.assertRaises(SystemExit, tabs.model_inspection_r_parte, None, {'modelo': 'm', 'parte': parte})

    def test_extrai_em_outro_processo_e_a_lista_mostra_o_total(self):
        self.ms.append({'id': os.path.join(self.dir, 'x', 'm.gguf'), 'nome': 'm', 'gb': .1, 'tam': 6})       # same name, a file that does not open
        a, b = tabs._insp_modelos()
        roda = subprocess.run
        def run(c, **k):                                                    # the other process writes to the test folder
            return roda([*c[:3], sys.executable, '-B', '-c', f'import sys, tabs; tabs.model_inspection_PASTA = {tabs.model_inspection_PASTA!r}; tabs._insp_extrai(*sys.argv[1:])', *c[-2:]], **k)
        with patch.object(subprocess, 'run', run):
            tabs._insp_roda(list(tabs._insp_modelos().items()))
        e = tabs.model_inspection_r_estado(None, {})
        self.assertEqual({m['id']: m['palavras'] for m in e['modelos']}, {a: 12, b: None})
        self.assertEqual((len(e['job']['erros']), e['job']['feitos'], e['job']['rodando']), (1, 2, False))
        self.ms[0]['tam'] = 7                                               # the model file changed
        self.assertEqual({m['palavras'] for m in tabs.model_inspection_r_estado(None, {})['modelos']}, {None})


class PulsoKL(unittest.TestCase):
    """The Measure KL button, without a model: what it turns on, what it compares, what it stores and what it puts back."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.V = np.eye(4, 8, dtype=np.float32)
        np.save(os.path.join(self.dir, '20260101-000000.npy'), self.V * 3)                   # the stored direction does not need to have length 1
        json.dump([{'texto': t} for t in 'abc'], open(os.path.join(self.dir, 't.json'), 'w'))
        self.s = SimpleNamespace(modelo='m.gguf', tensores={f'blk.{k}.x.weight': {'dims': [8, 8]} for k in range(4)}, est={'editados': {}})
        self.ligado, self.pedidos, self.voltou, self.diario = {}, [], [], []
        caso = {'id': '20260101-000000', 'dose': 2, 'fim': {'quando': 'x'}, 'ajuste': [{'camada': 1, 'modo': 'afrouxar', 'pecas': []}, {'camada': 2, 'modo': 'tensionar', 'pecas': []}]}
        srv = SimpleNamespace(TRAVA=threading.Lock(), sessao=lambda: self.s, _api=lambda: 'http://x', _diario=lambda **k: self.diario.append(k))

        def poe(k, vetor=None, forca=0):
            self.ligado.pop(k, None)
            self.s.est['editados'].pop(f'blk.{k}.x.weight', None)
            if forca:
                self.ligado[k] = (vetor, forca)
                self.s.est['editados'][f'blk.{k}.x.weight'] = ['x']

        def proxima(modelo, texto):
            """Original: a at 70%. With the adjustment: a at 50% and, in text c, the most likely word becomes b. Random direction: a at 65%."""
            self.pedidos.append((texto, {k: f for k, (_, f) in self.ligado.items()}))
            if not self.ligado:
                p = {'a': .7, 'b': .2}
            elif all(np.allclose(v, self.V[k]) for k, (v, _) in self.ligado.items()):
                p = {'a': .3, 'b': .6} if texto == 'c' else {'a': .5, 'b': .4}
            else:
                p = {'a': .65, 'b': .25}
            return {w: math.log(x) for w, x in p.items()}

        def devolve(nomes):
            self.voltou.append(list(nomes))
            self.ligado.clear()
            self.s.est['editados'].clear()

        for p in (patch.object(tabs, 'CASOS', self.dir), patch.object(tabs, 'CASO', caso), patch.object(tabs, 'BASE', {}), patch.object(tabs, 'pulse_SRV', srv),
                  patch.object(tabs, 'KL_TEXTOS', os.path.join(self.dir, 't.json')), patch.object(tabs, 'KL_GUARDA', os.path.join(self.dir, 'g.json')),
                  patch.object(tabs, '_pecas', lambda k: [f'blk.{k}.x.weight'] if k < 4 else []), patch.object(tabs, '_pulse_poe', poe), patch.object(tabs, '_kl_proxima', proxima),
                  patch.object(tabs, '_pulse_liga', lambda L: ['n']), patch.object(tabs, '_devolve', devolve), patch.dict(tabs.pulse_JOB, rodando=True, pct=0),
                  patch.object(tabs.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'{"data": [{"id": "m"}]}'))):
            p.start()
            self.addCleanup(p.stop)
        tabs.PARAR.clear()
        self.addCleanup(tabs.PARAR.clear)

    def kl(self, p, q):
        return sum(x * math.log(x / y) for x, y in zip(p + [1 - sum(p)], q + [1 - sum(q)]))

    def test_mede_o_ajuste_e_o_controle_e_devolve(self):
        tabs._pulse_kl()
        K = tabs.CASO['kl']
        o, e = [.7, .2], [.5, .4]
        self.assertAlmostEqual(K['ajuste'][0], (2 * self.kl(o, e) + self.kl(o, [.3, .6])) / 3, places=4)
        self.assertEqual((K['ajuste'][1], K['pontos'], K['de'], len(K['acaso'])), (.3333, 3, 10, 10))
        self.assertAlmostEqual(K['acaso'][0][0], self.kl(o, [.65, .25]), places=4)
        self.assertEqual(K['acaso'][0][1], 0)
        self.assertEqual(self.pedidos[0], ('a', {}))                                          # the original is measured with everything in place
        self.assertEqual(self.pedidos[3][1], {1: 2, 2: -2})                                   # ablation with the strength, amplification with it negative
        self.assertEqual((len(self.pedidos), self.voltou, self.ligado), (3 * 12, [['n']], {}))
        self.assertEqual(json.load(open(os.path.join(self.dir, '20260101-000000.json')))['kl'], K)
        self.assertEqual(self.diario[0]['evento'], 'pulso_kl')

    def test_original_e_controle_medidos_uma_vez_so(self):
        tabs._pulse_kl()
        antes, K = len(self.pedidos), tabs.CASO['kl']
        tabs._pulse_kl()
        self.assertEqual((len(self.pedidos) - antes, tabs.CASO['kl']['ajuste'], tabs.CASO['kl']['acaso']), (3, K['ajuste'], K['acaso']))
        tabs.CASO['dose'] = 1                                                                 # outra forca: controle novo, original o mesmo
        antes = len(self.pedidos)
        tabs._pulse_kl()
        self.assertEqual(len(self.pedidos) - antes, 3 * 11)

    def test_parar_devolve_e_guarda_o_que_ja_mediu(self):
        certo = tabs._kl_proxima

        def para_no_meio(modelo, texto):
            if len(self.pedidos) == 3 * 4 + 1:                                                # in the middle of the third control
                tabs.PARAR.set()
            return certo(modelo, texto)
        with patch.object(tabs, '_kl_proxima', para_no_meio):
            tabs._pulse_kl()
        self.assertEqual((len(tabs.CASO['kl']['acaso']), self.voltou, self.ligado), (2, [['n']], {}))
        tabs.PARAR.set()                                                                      # stopped before measuring the adjustment: the previous KL stays
        tabs._pulse_kl()
        self.assertEqual(len(tabs.CASO['kl']['acaso']), 2)

    def test_recusa_ajuste_de_outro_modelo_e_caso_sem_ajuste(self):
        with patch.object(pv, 'iniciar', lambda job, fn, quem, oque, antes: 'foi'):
            self.assertEqual(tabs.pulse_r_kl(None, {'id': '20260101-000000'}), 'foi')
            self.assertRaises(SystemExit, tabs.pulse_r_kl, None, {'id': '20260102-000000'})
            tabs.CASO['ajuste'] = []
            self.assertRaises(SystemExit, tabs.pulse_r_kl, None, {'id': '20260101-000000'})
        tabs.CASO['ajuste'] = [{'camada': 9, 'modo': 'afrouxar', 'pecas': []}]                # layer the loaded model does not have
        self.assertRaises(SystemExit, tabs._pulse_kl)
        tabs.CASO['ajuste'] = [{'camada': 1, 'modo': 'afrouxar', 'pecas': []}]
        self.s.tensores['blk.1.x.weight']['dims'] = [8, 16]                                   # direction of another size
        self.assertRaises(SystemExit, tabs._pulse_kl)
        self.assertEqual((self.pedidos, self.voltou), ([], []))

    def test_ajuste_que_nao_entrou_nao_e_medido(self):
        with patch.object(tabs, '_pulse_poe', lambda k, vetor=None, forca=0: None):
            self.assertRaises(RuntimeError, tabs._pulse_kl)
        self.assertEqual((len(self.pedidos), self.voltou, 'kl' in tabs.CASO), (3, [['n']], False))


class Visuais(unittest.TestCase):
    """Tracks per layer and Timeline: the math that crosses the measurements and the log summary."""

    def test_medidas_que_andam_juntas(self):
        import model_tabs as m
        r = np.random.default_rng(3)
        x, ruido = r.normal(size=40), r.normal(size=40)
        t = [m._vis_trilha(i, g, i, 'trace', dict(enumerate(v)), 40) for i, g, v in (('a', 'A', x), ('b', 'B', x * 2 + ruido * .1), ('c', 'C', ruido), ('d', 'A', x))]
        c = m._vis_cruza(t)
        junto = {l[0]: l for l in c['a']}
        self.assertNotIn('d', junto)                          # the same group is not compared
        self.assertTrue(junto['b'][3] and junto['b'][1] > .9)
        self.assertFalse(junto['c'][3])

    def test_camada_vizinha_parecida_vale_menos_pontos(self):
        import model_tabs as m
        r = np.random.default_rng(1)
        a, b = np.cumsum(r.normal(size=40)), np.cumsum(r.normal(size=40))
        liso, solto = m._vis_par(a, b), m._vis_par(r.normal(size=40), r.normal(size=40))
        self.assertLess(liso[1], 20)
        self.assertGreater(solto[1], 25)
        self.assertIsNone(m._vis_par([1.0] * 5 + [None] * 35, list(range(40))))

    def test_zerada_conta_os_dois_lotes(self):
        import model_tabs as m
        por = {c: {'teste': {l: {'total': {'original': 20, 'atual': 20 - int(c)}, 'assuntos': {'datas': {'original': 2, 'atual': 1}}} for l in 'AB'}} for c in '012'}
        t = m._vis_zeradas(por, 3)
        self.assertEqual([x['id'] for x in t], ['zera.total'])      # a subject with fewer than 10 hits is left out
        self.assertEqual(t[0]['v'], [0, 5, 10])

    def test_rastro_e_irmas_viram_trilhas(self):
        import model_tabs as m
        rastro = {'cabecas': 32, 'camadas': [{'l': 0, 'mediana': 1.5, 'muito': 9}, {'l': 2, 'mediana': 30, 'muito': 4}]}
        irmas = {'especialistas': 200, 'camadas': [0, 1, 2], 'acaso': .0005, 'tabela': [[0, 1, 20, .4, 0], [0, 2, 50, .4, 0], [1, 2, 100, .4, 0]]}
        t = {x['id']: x for x in m._vis_disco(rastro, irmas, 3)}
        self.assertEqual([t[k]['v'] for k in ('ssm.meia', 'ssm.longa', 'irmas.seguinte', 'irmas.maior')], [[1.5, None, 30], [9, None, 4], [10, 50, None], [25, 50, 50]])
        self.assertIn('0,05%', t['irmas.maior']['dica'])
        self.assertEqual(m._vis_disco({}, {}, 3), [])
        self.assertEqual(len(m._vis_monta('x', 3, {}, {}, {}, [], None, None, {}, [], rastro, irmas)['trilhas']), 4)

    def test_medida_de_arquivo_trocado_nao_vale(self):
        import model_tabs as m
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        with open(os.path.join(d, 'x.json'), 'w') as f:
            json.dump({'tam': 5, 'quando': 'hoje'}, f)
        arq = os.path.join(d, 'x-00001-of-00002.gguf')
        um = m._vis_modelo_id([os.path.join(d, 'x-00002-of-00002.gguf')])
        self.assertEqual(um, os.path.realpath(arq))
        for tam, tem in ((5, True), (6, False)):
            with patch.object(m, 'RM_PASTA', d), patch.object(m, 'LT_PASTA', d + '/nada'), patch.object(m.tabs, '_insp_modelos', lambda: {'x': {'id': arq, 'tam': tam}}):
                r, i = m._vis_salvas(um)
            self.assertEqual((bool(r), i), (tem, {}))

    def test_diario_em_levas_e_leitura_do_que_cresceu(self):
        import model_tabs as m
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        arq = os.path.join(d, 'diario.jsonl')
        lin = lambda s, e, **k: json.dumps({'quando': f'26/12/2026 10:{s // 60:02d}:{s % 60:02d}', 'evento': e, **k}) + '\n'
        with open(arq, 'w') as f:
            f.write(lin(0, 'janela: fechada') + lin(1, 'manual: por', pedido={'t': 'blk.3.ffn_down_exps.weight'}) + lin(5, 'manual: por', pedido={'t': 'blk.4.attn_output.weight'})
                    + lin(90, 'manual: por', pedido={'t': 'blk.3.attn_output.weight'}) + lin(100, 'janela: reaberta') + 'lixo\n')
        with patch.dict(m._VIS_DIA, marca=None, linhas=[]):
            r = m._vis_tempo(m._vis_diario(arq))
            self.assertEqual([b['n'] for b in r['blocos']], [2, 1])
            self.assertEqual(r['blocos'][0]['cam'], {3: 1, 4: 1})
            self.assertEqual([round(b - a) for a, b in r['portas']], [100])
            with open(arq, 'a') as f:
                f.write(lin(200, 'pulso', ajuste=[[7, 2]]) + '{"quando": "26/12')       # a ultima linha ainda esta sendo escrita
            r = m._vis_tempo(m._vis_diario(arq))
            self.assertEqual([(b['faixa'], b['n']) for b in r['blocos']], [('mao', 2), ('mao', 1), ('pulse', 1)])
            self.assertEqual(r['blocos'][2]['cam'], {7: 1})

    def test_paginas_no_painel(self):
        t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'panel.html'), encoding='utf-8').read()
        for a in ('answer_grid', 'expert_board', 'word_circuit', 'layer_tracks', 'edit_timeline'):
            self.assertEqual(t.count(f'<!-- ===== TAB {a} (page {a}.html) ===== -->\n'), 1)
            self.assertIn(f"'/{a}']", t)


class PalavrasNaNuvem(unittest.TestCase):
    """Shapes: in the input table and in the output table the point is the word with the same number in the vocabulary extracted by Model inspection."""
    PALAVRAS = ['download', '␣download', '\\n', '/Download', 'rei', '␣rei', 'reino', '12', '1', '␣a␣b']

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        n = len(self.PALAVRAS)
        self.ms = {'m': {'id': '/modelos/m-00001-of-00003.gguf', 'nome': 'm', 'tam': 5}, 'outro': {'id': '/modelos/outro.gguf', 'nome': 'outro', 'tam': 7},
                   'solto': {'id': '/modelos/solto.gguf', 'nome': 'solto', 'tam': 9}}
        self.extraidas = {'m': n}
        self.ts = {'token_embd.weight': {'dims': [16, n], 'arq': '/modelos/m-00002-of-00003.gguf'}, 'output.weight': {'dims': [16, n], 'arq': '/modelos/m-00003-of-00003.gguf'},
                   'blk.0.attn_q.weight': {'dims': [16, n], 'arq': '/modelos/m-00002-of-00003.gguf'}, 'de_fora.weight': {'dims': [16, n], 'arq': '/modelos/ninguem.gguf'}}
        os.makedirs(os.path.join(self.dir, 'm'))
        with open(os.path.join(self.dir, 'm', 'vocabulary.tsv'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(f'{i}\t{p}\t{"controle" if i == 2 else "normal"}\n' for i, p in enumerate(self.PALAVRAS)))
        for p in (patch.object(tabs, '_insp_modelos', lambda: self.ms), patch.object(tabs, '_insp_indice', lambda nome, m: {'palavras': self.extraidas[nome]} if nome in self.extraidas else {}),
                  patch.object(tabs, 'model_inspection_PASTA', self.dir), patch.object(model_tabs, '_tensores', lambda p='': self.ts), patch.object(model_tabs, '_serve', lambda t: True),
                  patch.object(model_tabs, '_qual', lambda p: p), patch.object(pv, 'fim', teste_unificacao_Base.fim), patch.dict(model_tabs._VOCAB, chave=None)):
            p.start()
            self.addCleanup(p.stop)

    def pede(self, **q):
        return model_tabs.r_palavras(None, {'t': 'token_embd.weight', **q})

    def recusa(self, trecho, **q):
        with self.assertRaises(SystemExit) as e:
            self.pede(**q)
        self.assertIn(trecho, e.exception.msg)

    def test_so_as_duas_tabelas_de_palavras_ligam(self):
        liga = lambda n: model_tabs._vocab_liga(n, self.ts[n])
        self.assertEqual(liga('token_embd.weight'), {'tabela': 'entrada', 'modelo': 'm', 'pronto': True})
        self.assertEqual(liga('output.weight'), {'tabela': 'saida', 'modelo': 'm', 'pronto': True})       # another part of the same split file
        self.assertIsNone(liga('blk.0.attn_q.weight'))                                                   # same size, but the point is a direction
        self.assertIsNone(model_tabs._vocab_liga('token_embd.weight', self.ts['de_fora.weight']))        # file outside the Model inspection list
        self.recusa('não são palavras', t='blk.0.attn_q.weight', ids=[0])

    def test_vocabulario_de_outro_tamanho_nao_liga(self):
        self.extraidas['m'] = len(self.PALAVRAS) + 1
        self.assertIsNone(model_tabs._vocab_liga('token_embd.weight', self.ts['token_embd.weight']))
        self.recusa('não são palavras', ids=[0])

    def test_sem_extrair_diz_onde_extrair(self):
        self.extraidas.clear()
        self.assertEqual(model_tabs._vocab_liga('token_embd.weight', self.ts['token_embd.weight']), {'tabela': 'entrada', 'modelo': 'm', 'pronto': False})
        self.recusa('Inspeção do modelo', ids=[0])

    def test_numero_da_linha_e_o_numero_da_palavra(self):
        self.assertEqual(self.pede(ids=[3, 0, 2])['palavras'], [[3, '/Download', 'normal'], [0, 'download', 'normal'], [2, '\\n', 'controle']])
        self.assertEqual(self.pede(t='output.weight', ids=[9])['palavras'], [[9, '␣a␣b', 'normal']])
        for ruim in ([len(self.PALAVRAS)], [-1], ['3'], [True], [], 3, list(range(201))):
            with self.assertRaises(SystemExit, msg=ruim):
                self.pede(ids=ruim)

    def test_busca_por_texto_e_por_numero(self):
        ids = lambda b: self.pede(busca=b)['ids']
        self.assertEqual(ids('download'), [0, 1, 3])            # the equal ones (with and without a leading space), then the one that contains it
        self.assertEqual(ids('DOWNLOAD'), [0, 1, 3])
        self.assertEqual(ids('rei'), [4, 5, 6])
        self.assertEqual(ids(' rei'), [5])                      # leading space typed: only the form with a space
        self.assertEqual(ids('a b'), [9])
        self.assertEqual(ids('1'), [1, 8, 7])                   # word number 1, the word "1", the one that contains 1
        self.assertEqual(ids('12'), [7])
        self.assertEqual(ids('zzz'), [])
        r = self.pede(busca='rei')
        self.assertEqual((r['achados'], r['itens']), (3, [[4, 'rei', 'normal'], [5, '␣rei', 'normal'], [6, 'reino', 'normal']]))
        self.recusa('Escreva', busca='  ')

    def test_lista_e_acesos_tem_teto(self):
        with patch.object(model_tabs, 'PALAVRAS_LISTA', 2), patch.object(model_tabs, 'PALAVRAS_ACESAS', 3):
            r = self.pede(busca='o')
        self.assertEqual((r['achados'], len(r['itens']), len(r['ids'])), (4, 2, 3))

    def test_arquivo_fora_do_formato_nao_vira_palavra_errada(self):
        with open(os.path.join(self.dir, 'm', 'vocabulary.tsv'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(f'{i + 1}\t{p}\tnormal\n' for i, p in enumerate(self.PALAVRAS)))
        self.recusa('fora do formato', ids=[0])

    def test_modelo_da_inspecao_abre_o_perfil_dele(self):
        perfis = {'p1': {'arquivos': ['/modelos/m-00002-of-00003.gguf', '/modelos/m-00003-of-00003.gguf']}, 'p2': {'arquivos': ['/modelos/x.gguf']}}
        with patch.object(model_tabs, '_perfis', lambda: perfis), patch.object(model_tabs, '_carregado', lambda: ['/modelos/outro.gguf']):
            self.assertEqual(model_tabs.r_palavras(None, {'modelo': 'm'}), {'perfil': 'p1', 'tensor': 'token_embd.weight'})
            self.assertEqual(model_tabs.r_palavras(None, {'modelo': 'outro'})['perfil'], '')              # the loaded one, without a profile
            for nome, trecho in (('solto', 'não tem perfil'), ('nenhum', 'não está na lista')):
                with self.assertRaises(SystemExit) as e:
                    model_tabs.r_palavras(None, {'modelo': nome})
                self.assertIn(trecho, e.exception.msg)

    def test_a_nuvem_diz_se_os_pontos_sao_palavras(self):
        import numpy as np
        n = len(self.PALAVRAS)
        z = {'pl': np.zeros((n, 3), np.int16), 'pc': np.zeros((16, 3), np.int16), 'el': np.array([1., 0, 0], np.float32), 'ec': np.array([1., 0, 0], np.float32),
             'li': np.zeros(0, np.int32), 'lv': np.zeros((0, 3), np.float32), 'ci': np.zeros(0, np.int32), 'cv': np.zeros((0, 3), np.float32), 'seg': np.float32(0)}
        with patch.object(model_tabs, '_pega', lambda nome, perfil='': (dict(self.ts[nome], tipo='F32'), z, True)):
            self.assertEqual(model_tabs.r_ver(None, {'t': 'token_embd.weight'})['palavras'], {'tabela': 'entrada', 'modelo': 'm', 'pronto': True})
            self.assertEqual(model_tabs.r_ver(None, {'t': 'output.weight', 'lado': 'colunas'})['palavras']['tabela'], 'saida')
            self.assertIsNone(model_tabs.r_ver(None, {'t': 'blk.0.attn_q.weight'})['palavras'])


class PulsoNaNuvem(unittest.TestCase):
    """Shapes: in the tensors the pulse touches, lights up the columns that hold more of the case direction than of random directions."""
    CAMADAS, LARGURA, COLUNAS = 3, 256, 64

    def setUp(self):
        import numpy as np
        self.np = np
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        g = np.random.default_rng(5)
        self.V = g.standard_normal((self.CAMADAS, self.LARGURA)).astype(np.float32)
        self.V /= np.linalg.norm(self.V, axis=1, keepdims=True)
        self.W = g.standard_normal((self.LARGURA, self.COLUNAS)).astype(np.float32)
        self.W[:, 7] = 30 * self.V[1] + .2 * self.W[:, 7]              # column 7 writes towards the model's side, in layer 1
        self.W[:, 20] = -50 * self.V[1] + .2 * self.W[:, 20]           # column 20 writes towards the side of the right answer
        self.caso('20261225-100000', self.V, camadas=[{'volta': 0, 'camada': 1, 'fica': True, 'afrouxar': 1.5, 'tensionar': -1.25, 'acaso': -.5}, {'volta': 1, 'camada': 1, 'fica': False, 'afrouxar': 9}])
        self.caso('20261224-100000', g.standard_normal((48, 2560)).astype(np.float32))        # from another model: another number of layers and another size
        self.ts = {f'blk.{k}.{f}.weight': {'dims': [self.COLUNAS, self.LARGURA]} for k in range(self.CAMADAS) for f in ('ffn_down_shexp', 'attn_q')}
        for p in (patch.object(tabs, 'CASOS', self.dir), patch.object(model_tabs, '_tensores', lambda p='': self.ts), patch.object(model_tabs, '_serve', lambda t: True),
                  patch.object(model_tabs, '_qual', lambda p: p), patch.object(model_tabs, '_matriz', lambda t: self.W), patch.object(pv, 'fim', teste_unificacao_Base.fim)):
            p.start()
            self.addCleanup(p.stop)

    def caso(self, i, V, **mais):
        self.np.save(os.path.join(self.dir, i + '.npy'), V)
        with open(os.path.join(self.dir, i + '.json'), 'w', encoding='utf-8') as f:
            json.dump(dict({'id': i, 'quando': '25/12 10:00', 'pergunta': 'Quantos?', 'ponto': 1, 'palavras': [{'i': 0, 'p': 'A', 'quer': 'A'}, {'i': 1, 'p': ' Dem', 'quer': ' The'}]}, **mais), f)

    def pede(self, **q):
        return model_tabs.r_pulso(None, {'t': 'blk.1.ffn_down_shexp.weight', **q})

    def test_so_as_pecas_que_o_pulso_mexe(self):
        self.assertEqual(model_tabs._pulso_camada('blk.12.ssm_out.weight'), 12)
        self.assertEqual(model_tabs._pulso_camada('blk.3.attn_output.weight'), 3)
        for n in ('blk.1.attn_q.weight', 'token_embd.weight', 'output.weight', 'blk.1.ffn_down_shexp.bias'):
            self.assertIsNone(model_tabs._pulso_camada(n), n)
        with self.assertRaises(SystemExit) as e:
            self.pede(t='blk.1.attn_q.weight')
        self.assertIn('não mexe', e.exception.msg)

    def test_lista_so_os_casos_deste_modelo(self):
        r = self.pede()
        self.assertEqual((r['camada'], [c['id'] for c in r['casos']]), (1, ['20261225-100000']))
        c = r['casos'][0]
        self.assertEqual((c['certa'], c['modelo'], c['pergunta']), ('␣Dem', '␣The', 'Quantos?'))
        self.assertEqual(c['testes'], {'pulsos': 1, 'medidas': 2, 'passou': 1, 'efeito': 'dividido', 'afrouxar': [1.5, 9.0], 'tensionar': [-1.25, -1.25], 'acaso': [-.5, -.5]})
        self.assertEqual(self.pede(t='blk.0.ffn_down_shexp.weight')['casos'][0]['testes'], {'pulsos': 1, 'medidas': 0, 'passou': 0, 'efeito': None})      # layer the pulse did not measure

    def test_teste_novo_do_pulso_entra_sozinho(self):
        """Another pulse on the same case (same direction) adds to the layer's measurements, with nothing else needed: the case file only has to appear on disk."""
        self.caso('20261225-120000', self.V, camadas=[{'volta': 0, 'camada': 1, 'fica': True, 'afrouxar': 2., 'tensionar': 0., 'acaso': .25}])
        self.caso('20261225-140000', self.V)                                                            # the same path, still without a pulse: shows what the others measured
        outra = self.np.random.default_rng(8).standard_normal(self.V.shape).astype(self.np.float32)
        self.caso('20261225-130000', outra, camadas=[{'volta': 0, 'camada': 1, 'fica': False, 'afrouxar': -3.}])      # another question: another direction, not mixed
        t = {c['id']: c['testes'] for c in self.pede()['casos']}
        junto = {'pulsos': 2, 'medidas': 3, 'passou': 2, 'efeito': 'sim', 'afrouxar': [1.5, 9.0], 'tensionar': [-1.25, 0.0], 'acaso': [-.5, .25]}
        self.assertEqual((t['20261225-100000'], t['20261225-120000'], t['20261225-140000']), (junto, junto, junto))
        self.assertEqual(t['20261225-130000'], {'pulsos': 1, 'medidas': 1, 'passou': 0, 'efeito': 'nao', 'afrouxar': [-3.0, -3.0]})
        self.assertEqual(self.pede(caso='20261225-120000')['caso']['testes'], junto)

    def test_caso_sem_pulso_diz_que_nao_tem(self):
        self.caso('20261225-150000', self.np.random.default_rng(3).standard_normal(self.V.shape).astype(self.np.float32))
        t = {c['id']: c['testes'] for c in self.pede()['casos']}
        self.assertEqual(t['20261225-150000'], {'pulsos': 0, 'medidas': 0, 'passou': 0, 'efeito': None})

    def test_acende_as_colunas_da_direcao_com_o_sinal(self):
        r = self.pede(caso='20261225-100000')
        self.assertEqual([j for j, _ in r['ids']], [20, 7])                                             # a mais forte primeiro
        self.assertEqual((r['acima'], r['modelo'], r['certa'], r['pontos'], r['sorteios']), (2, 1, 1, self.COLUNAS, model_tabs.PULSO_SORTEIOS))
        cos = dict(r['ids'])
        self.assertGreater(cos[7], .9)
        self.assertLess(cos[20], -.9)
        self.assertLess(r['limite'], .5)
        self.assertAlmostEqual(r['maior'], abs(cos[20]), places=3)

    def test_a_medida_de_todos_os_pontos_vai_para_o_eixo(self):
        """The screen puts the measurement on the horizontal axis: it needs the cosine of every column, lit or not, in tenths of a thousandth."""
        r = self.pede(caso='20261225-100000')
        cos, _ = model_tabs._pulso_conta(self.W, self.V[1])
        self.assertEqual(len(r['cos']), self.COLUNAS)
        self.assertEqual(r['cos'], [int(round(float(v) * 10000)) for v in cos])
        self.assertGreater(r['cos'][7], 9000)
        self.assertLess(r['cos'][20], -9000)
        self.assertEqual({j: v for j, v in r['ids']}, {j: round(r['cos'][j] / 10000, 4) for j, _ in r['ids']})
        self.assertGreaterEqual(model_tabs.PULSO_SORTEIOS, 200)

    def test_o_cosseno_e_a_parte_que_o_pulso_tira(self):
        """The same math as aplicar_direcao with strength 1: what leaves each column, as a fraction of its length."""
        np, r = self.np, self.V[1].astype(self.np.float64)
        cos, _ = model_tabs._pulso_conta(self.W, r)
        depois = self.W - np.outer(r, r @ self.W)
        saiu = np.linalg.norm(self.W - depois, axis=0) / np.linalg.norm(self.W, axis=0)
        np.testing.assert_allclose(np.abs(cos), saiu, rtol=1e-5)

    def test_direcao_de_outra_camada_nao_acende(self):
        self.assertEqual(self.pede(t='blk.0.ffn_down_shexp.weight', caso='20261225-100000')['ids'], [])
        self.assertEqual(self.pede(t='blk.2.ffn_down_shexp.weight', caso='20261225-100000')['acima'], 0)

    def test_o_limite_e_o_maior_valor_do_sorteio(self):
        np = self.np
        cos, limite = model_tabs._pulso_conta(self.W, self.V[0], sorteios=4, semente=9)
        S = np.random.default_rng(9).standard_normal((4, self.LARGURA))
        S /= np.linalg.norm(S, axis=1, keepdims=True)
        self.assertAlmostEqual(limite, float(np.abs(S @ self.W / np.linalg.norm(self.W, axis=0)).max()), places=6)
        self.assertEqual(model_tabs._pulso_conta(self.W, self.V[0])[1], model_tabs._pulso_conta(self.W, self.V[2])[1])     # does not depend on the case

    def test_caso_desconhecido_ou_sem_direcao(self):
        for caso, trecho in (('20261224-100000', 'não é deste modelo'), ('20260101-000000', 'não é deste modelo')):
            with self.assertRaises(SystemExit) as e:
                self.pede(caso=caso)
            self.assertIn(trecho, e.exception.msg)
        V = self.V.copy()
        V[1] = 0
        self.caso('20261225-110000', V)
        with self.assertRaises(SystemExit) as e:
            self.pede(caso='20261225-110000')
        self.assertIn('não tem direção', e.exception.msg)

    def test_a_nuvem_diz_se_aceita_os_casos(self):
        np = self.np
        z = {'pl': np.zeros((self.LARGURA, 3), np.int16), 'pc': np.zeros((self.COLUNAS, 3), np.int16), 'el': np.array([1., 0, 0], np.float32), 'ec': np.array([1., 0, 0], np.float32),
             'li': np.zeros(0, np.int32), 'lv': np.zeros((0, 3), np.float32), 'ci': np.zeros(0, np.int32), 'cv': np.zeros((0, 3), np.float32), 'seg': np.float32(0)}
        with patch.object(model_tabs, '_pega', lambda nome, perfil='': (dict(self.ts[nome], tipo='F32', arq='/x.gguf'), z, True)), patch.object(model_tabs, '_vocab_liga', lambda n, t: None):
            self.assertTrue(model_tabs.r_ver(None, {'t': 'blk.1.ffn_down_shexp.weight', 'lado': 'colunas'})['pulso'])
            self.assertFalse(model_tabs.r_ver(None, {'t': 'blk.1.attn_q.weight'})['pulso'])


class Metodos(teste_unificacao_Base):
    """The six method tabs, without a model: an "engine" that answers from what is in the fake memory."""
    FAM, N = 'attn_output', 8

    def setUp(self):
        super().setUp()
        self.m = model_tabs
        s, rng, partes, pos = self.s, np.random.default_rng(4), [], 0
        s.tensores, s.ende = {}, {}
        for c in range(self.N):
            for f, tipo in ((self.FAM, 'Q8_0'), ('ssm_out', 'F32')):
                n = 32 * 12
                if tipo == 'Q8_0':
                    b = np.zeros(n // 32, pv.Q8)
                    b['d'], b['q'] = .01, rng.integers(-127, 128, (n // 32, 32))
                else:
                    b = rng.standard_normal(n).astype('<f4')
                nome, b = f'blk.{c}.{f}.weight', b.tobytes()
                s.tensores[nome] = {'dims': [32, 12], 'tipo': tipo, 'arq': s.modelo, 'pos': pos, 'bytes': len(b), 'n': n}
                s.ende[nome] = pos
                pos += len(b)
                partes.append(b)
        s.tensores['blk.0.ffn_gate_inp.weight'] = {'dims': [4, 4], 'tipo': 'F32', 'arq': s.modelo, 'pos': 0, 'bytes': 64, 'n': 16}
        s.tensores['blk.0.hc_attn_down_inject.weight'] = dict(s.tensores['blk.0.ffn_gate_inp.weight'], tipo='Q8_0')
        s.tensores['per_layer_token_embd.weight'] = dict(s.tensores['blk.0.ffn_gate_inp.weight'], tipo='IQ4_NL')
        s.disco = b''.join(partes)
        open(s.modelo, 'wb').write(s.disco)
        s.mem.b[:] = s.disco
        s.est.update(ende=s.ende, editados={}, posse={})
        self.regra, self.vezes, self.quebra = {}, 0, None
        for alvo, k, v in ((self.m, 'method_tools_SRV', srv), (self.m, 'MT_PASTA', self.pasta + '/mt'), (self.m, 'MT_EVITAR', self.pasta + '/evitar.json'), (self.m, 'MT_PAUSA', 0), (self.m, 'MT_RESPIRO', 0),
                           (tabs, 'pulse_SRV', srv), (tabs, 'CASOS', self.pasta + '/casos'), (srv, 'EDICOES', self.pasta + '/edicoes')):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        os.makedirs(self.pasta + '/casos')
        for f in self.m.MT_NOMES:
            self.m.MT_RES[f] = {}
            self.m.MT_JOB[f].update(rodando=False, passo='', pct=0, erro='', fim='')

    def nome(self, c, f=None):
        return f'blk.{c}.{f or self.FAM}.weight'

    def mexida(self, n):
        t, e = self.s.tensores[n], self.s.ende[n]
        return bytes(self.s.mem.b[e:e + t['bytes']]) != self.s.disco[t['pos']:t['pos'] + t['bytes']]

    def pedir(self, texto, n):
        """The answer is "ouro" when the text's rule holds for the set of touched tensors; otherwise "chumbo"."""
        self.vezes += 1
        if self.quebra and self.vezes > self.quebra:
            raise OSError('o motor caiu')
        ed = {x for x in self.s.ende if self.mexida(x)}
        r = self.regra[texto](ed)
        r = r if isinstance(r, str) else 'ouro' if r else 'chumbo'
        lp = -float(len(ed & self.leves)) / 10 if hasattr(self, 'leves') else 0.
        return r, [(r, lp, [(r, lp)])]

    def roda(self, f, q):
        getattr(self.m, f + '_r_iniciar')(None, q)
        self.espera()
        return self.m.MT_RES[f]

    def limpo(self):
        self.assertTrue(self.s.igual() and not self.s.est['editados'] and not os.path.exists(measurements._arq('andamento.json')))

    # ---- effect test
    def test_efeito_separa_a_peca_das_irmas_e_devolve(self):
        a, z = self.nome(2), iter(range(99))
        self.regra = {'da peca': lambda ed: a in ed, 'de qualquer': bool, 'cega': lambda ed: False, 'instavel': lambda ed: f'x{next(z)}'}
        self.leves = {a}
        R = self.roda('effect_test', {'pecas': [a], 'vezes': '0', 'sorteio': 3, 'perguntas': 'da peca | ouro\nde qualquer\ncega\ninstavel'})
        self.assertEqual(self.m.MT_JOB['effect_test']['erro'], '')
        v = R['veredito']
        self.assertEqual((v['firmes'], v['cegas'], v['voltou'], R['bytes_fora']), ([0, 1, 2], [], 3, 0))     # the blind one changed only the chance
        p = v['pecas'][0]
        self.assertEqual((p['texto'], p['chance'], p['irmas'], p['frase'], p['ganhou'], p['perdeu']), (2, 1, [1, 1, 1], 'mais', 1, 0))
        irmas = [e['nome'] for e in R['estados'] if e['tipo'] == 'sorteio']
        self.assertTrue(len(set(irmas)) == 3 and a not in irmas and all(self.FAM in n for n in irmas))
        self.limpo()
        self.assertEqual(self.m._mt_estado('effect_test')['guardados'], [R['id']])

    def test_efeito_que_nao_muda_nada(self):
        self.regra = {'p': lambda ed: False}
        R = self.roda('effect_test', {'pecas': [self.nome(1, 'ssm_out')], 'vezes': '0,5'.replace(',', '.'), 'sorteio': 0, 'perguntas': 'p'})
        self.assertEqual((R['veredito']['pecas'][0]['frase'], R['veredito']['cegas']), ('nada', [0]))

    def test_motor_cai_no_meio_e_os_pesos_voltam(self):
        self.regra, self.quebra = {'p': bool}, 2
        R = self.roda('effect_test', {'pecas': [self.nome(2)], 'vezes': 0, 'sorteio': 0, 'perguntas': 'p'})
        self.assertIn('o motor caiu', self.m.MT_JOB['effect_test']['erro'])
        self.assertEqual(len(R['estados']), 2)
        self.assertEqual(len(self.le(self.m._mt_arq('effect_test', R['id']))['estados']), 2)                 # what was already measured stays stored
        self.limpo()

    def test_parar_devolve(self):
        def regra(ed):
            if ed:
                self.m.MT_PARA.set()
            return False
        self.regra = {'p': regra, 'q': bool}
        R = self.roda('effect_test', {'pecas': [self.nome(2), self.nome(3)], 'vezes': 0, 'sorteio': 0, 'perguntas': 'p\nq'})
        self.assertTrue(R['parada'] and self.m.MT_JOB['effect_test']['erro'] == '' and len(R['estados']) == 2)
        self.limpo()

    def test_lista_de_evitar_e_recusas(self):
        self.poe(self.m.MT_EVITAR, {self.nome(c): 'cai' for c in range(self.N) if c not in (2, 5)})
        self.regra = {'p': bool}
        R = self.roda('effect_test', {'pecas': [self.nome(2)], 'vezes': 0, 'sorteio': 3, 'perguntas': 'p'})
        self.assertEqual([e['nome'] for e in R['estados'] if e['tipo'] == 'sorteio'], [self.nome(5)])
        self.roda('effect_test', {'pecas': [self.nome(3)], 'vezes': 0, 'sorteio': 0, 'perguntas': 'p'})
        self.assertIn('lista de evitar', self.m.MT_JOB['effect_test']['erro'])
        self.limpo()
        for q, t in (({'pecas': []}, '1 a 6'), ({'pecas': [self.nome(2)]}, 'uma pergunta'), ({'pecas': [self.nome(2)], 'perguntas': 'p', 'vezes': '1'}, 'multiplicador'), ({'pecas': ['nada'], 'perguntas': 'p'}, 'does not exist')):
            self.recusa(lambda: self.m.effect_test_r_iniciar(None, q), t)
        self.assertIsNone(pv.DONO)

    def test_nao_entra_por_cima_de_edicao(self):
        self.regra = {'p': bool}
        self.s.mem.gravar(self.s.ende[self.nome(4)], b'\1' * 8)
        self.s.marcar(self.nome(4), 'escala')
        self.roda('effect_test', {'pecas': [self.nome(2)], 'vezes': 0, 'sorteio': 0, 'perguntas': 'p'})
        self.assertIn('Restore first', self.m.MT_JOB['effect_test']['erro'])
        self.assertTrue(self.mexida(self.nome(4)) and not self.mexida(self.nome(2)))

    def test_escala_igual_a_do_editor(self):
        for n in (self.nome(1), self.nome(1, 'ssm_out')):
            t = self.s.tensores[n]
            pv.percorrer(self.s, n, None, None, lambda x: x * .5)
            self.assertEqual(bytes(self.s.mem.b[self.s.ende[n]:self.s.ende[n] + t['bytes']]), self.m._mt_escala(t, .5))

    # ---- edicoes guardadas
    def salva(self, nome, muda):
        """Stores through the Weight editor an edit {tensor: {(row, column): value}} and goes back to the original."""
        for n, xs in muda.items():
            t, e = self.s.tensores[n], self.s.ende[n]
            bruto = bytes(self.s.mem.b[e:e + t['bytes']])
            x = pv.para_numeros(t['tipo'], bruto)
            y = x.copy()
            for (l, c), v in xs.items():
                y[l * 32 + c] = v
            self.s.mem.gravar(e, pv.para_bytes(t['tipo'], y, x, bruto))
            self.s.marcar(n, 'por')
        srv.a_salvar(self.s, {'nome': nome})
        for n in muda:
            pv.posse_restaurar(self.s, n)
        self.limpo()

    def test_edicao_guardada_volta_igual_e_por_blocos(self):
        n = self.nome(3)
        self.salva('a', {n: {(0, 0): 3., (1, 0): 3.}})
        self.salva('b', {n: {(1, 5): 9., (2, 0): 9.}})
        srv.a_carregar(self.s, {'nome': 'a'})
        t, e = self.s.tensores[n], self.s.ende[n]
        com_a = bytes(self.s.mem.b[e:e + t['bytes']])
        pv.posse_restaurar(self.s, n)
        A, B, d = self.m._mt_abre(self.s, 'salva:a')[n], self.m._mt_abre(self.s, 'salva:b')[n], pv.amostra_disco(t, 0, t['bytes'])
        self.assertEqual(A(d), com_a)
        b = [np.frombuffer(x, 'u1').reshape(-1, 34) for x in (d, A(d), B(d), B(A(d)), A(B(d)))]
        self.assertTrue((b[3][0] == b[1][0]).all() and (b[3][1:3] == b[2][1:3]).all() and (b[4][:2] == b[1][:2]).all() and (b[4][2] == b[2][2]).all() and (b[3][3:] == b[0][3:]).all())
        self.recusa(lambda: self.m._mt_abre(self.s, 'salva:../x'), 'Escolha')

    def test_ajuste_do_pulso_igual_a_aplicar_direcao(self):
        V = np.random.default_rng(1).standard_normal((self.N, 12)).astype('f4')
        np.save(self.pasta + '/casos/20260101-000000.npy', V)
        self.poe(self.pasta + '/casos/20260101-000000.json', {'id': '20260101-000000', 'pergunta': 'p', 'quando': 'x', 'fim': 1, 'dose': 2, 'ajuste': [{'camada': 2, 'modo': 'afrouxar'}, {'camada': 4, 'modo': 'tensionar'}]})
        self.poe(self.pasta + '/casos/20260101-000001.json', {'id': '20260101-000001', 'pergunta': 'outro modelo', 'quando': 'x', 'fim': 1, 'dose': 2, 'ajuste': [{'camada': 99, 'modo': 'afrouxar'}]})
        np.save(self.pasta + '/casos/20260101-000001.npy', np.ones((100, 7), 'f4'))
        with patch.object(tabs, 'pulse_FAMILIAS', ('attn_output', 'ssm_out')):
            es = self.m._mt_edicoes(self.s)
            self.assertEqual([(e['id'], len(e['pecas'])) for e in es], [('pulso:20260101-000000', 4)])
            E = self.m._mt_abre(self.s, es[0]['id'])
        for c, f in ((2, 2), (4, -2)):
            for fam in ('attn_output', 'ssm_out'):
                n = self.nome(c, fam)
                t, e = self.s.tensores[n], self.s.ende[n]
                pv.aplicar_direcao(self.s, V[c], f, [n[:-7]], quieto=True)
                self.assertEqual(E[n](pv.amostra_disco(t, 0, t['bytes'])), bytes(self.s.mem.b[e:e + t['bytes']]))

    def test_varias_direcoes_na_mesma_peca_igual_a_aplicar_direcao(self):
        a, b = np.random.default_rng(3).standard_normal((2, 12)).astype('f4')
        for ds in ([(a, 2), (b, -1)], [(a, 2), (a, 2)], [(a, 2), (b, 1), (a * .5, -3)], [(a, 1), (a * 0, 2)]):
            for n in (self.nome(2), self.nome(2, 'ssm_out')):
                t, e = self.s.tensores[n], self.s.ende[n]
                pv.aplicar_direcao(self.s, np.array([d for d, _ in ds]), [f for _, f in ds], [n[:-7]], quieto=True)
                self.assertEqual(self.m._mt_direcao(t, pv.amostra_disco(t, 0, t['bytes']), ds), bytes(self.s.mem.b[e:e + t['bytes']]))

    def test_sinal_sorteado_guarda_linhas_e_tamanho(self):
        t = self.s.tensores[self.nome(1, 'ssm_out')]
        d = pv.amostra_disco(t, 0, t['bytes'])
        x = np.frombuffer(d, '<f4')
        y = x.copy()
        y[32:64] += .25
        y[96:160] *= 2
        z = np.frombuffer(self.m._mt_sorteia(t, d, y.tobytes(), 1), '<f4')
        a, b = (y - x).reshape(12, 32), (z - x).reshape(12, 32)
        self.assertTrue(np.allclose(np.abs(a), np.abs(b), atol=1e-5) and not np.allclose(a, b))

    # ---- duas edicoes juntas
    def par(self, a, b, regra, perguntas, **k):
        self.salva('a', a)
        self.salva('b', b)
        self.regra = regra
        return self.roda('edit_pair', dict({'a': 'salva:a', 'b': 'salva:b', 'sorteio': False}, **perguntas, **k))

    def test_par_que_convive_nao_mede_a_outra_ordem(self):
        a, b = self.nome(1), self.nome(2)
        R = self.par({a: {(0, 0): 3.}}, {b: {(0, 0): 3.}}, {'pa': lambda ed: a in ed, 'pb': lambda ed: b in ed, 'g': lambda ed: 'azul'}, {'pa': 'pa | ouro', 'pb': 'pb | ouro', 'pg': 'g | azul'}, sorteio=True)
        self.assertEqual((self.m.MT_JOB['edit_pair']['erro'], R['veredito']['frase'], R['ordem_bytes'], R['comuns']), ('', 'convivem', 0, []))
        self.assertEqual([e['id'] for e in R['estados']], ['original', 'repetido', 'A', 'B', 'AB', 'A+sorteio', 'B+sorteio', 'volta'])
        self.limpo()

    def test_par_em_choque_com_ordem(self):
        n, e = self.nome(3), self.s.ende[self.nome(3)]
        val = lambda: pv.para_numeros('Q8_0', bytes(self.s.mem.b[e:e + 34]))[0]
        R = self.par({n: {(0, 0): 3.}}, {n: {(0, 0): 9.}}, {'pa': lambda ed: 2 < val() < 4, 'pb': lambda ed: val() > 8}, {'pa': 'pa | ouro', 'pb': 'pb | ouro'})
        v = R['veredito']
        self.assertEqual((v['frase'], v['perde'], v['A']['AB'], v['A']['BA'], v['B']['AB'], v['B']['BA'], v['ordem']), ('choque', ['A', 'B'], 0, 1, 1, 0, [0, 1]))
        self.assertGreater(R['ordem_bytes'], 0)
        self.limpo()

    def test_par_com_estrago_novo(self):
        a, b = self.nome(1), self.nome(2)
        R = self.par({a: {(0, 0): 3.}}, {b: {(0, 0): 3.}}, {'pa': lambda ed: a in ed, 'pb': lambda ed: b in ed, 'g': lambda ed: 'cinza' if len(ed) == 2 else 'azul'}, {'pa': 'pa | ouro', 'pb': 'pb | ouro', 'pg': 'g | azul'})
        self.assertEqual((R['veredito']['frase'], R['veredito']['novo']), ('estrago', {'AB': [2]}))

    def test_par_exige_palavra(self):
        self.recusa(lambda: self.m.edit_pair_r_iniciar(None, {'a': 'x', 'b': 'y', 'pa': 'sem palavra'}), 'Falta a palavra')
        self.recusa(lambda: self.m.edit_pair_r_iniciar(None, {'a': 'x', 'b': 'x'}), 'diferentes')

    # ---- edit bisect
    def test_reduz_acha_o_conjunto_minimo(self):
        ps, conta = [f'blk.{i}.x' for i in range(24)], []
        for alvo in ({3, 17}, {5}, {0, 1, 23}):
            conta.clear()

            def passa(xs):
                conta.append(1)
                n = len({ps[i] for i in alvo} & set(xs))
                return n == len(alvo), n / len(alvo)
            achou, minimo = self.m._mt_reduz(ps, passa, lambda x: x, 120)
            self.assertEqual((achou, minimo), ([ps[i] for i in sorted(alvo)], True))
            self.assertLess(len(conta), 60)
        achou, minimo = self.m._mt_reduz(ps, passa, lambda x: x, 6)
        self.assertTrue(not minimo and {ps[i] for i in alvo} <= set(achou))

    def test_pecas_do_efeito_de_ponta_a_ponta(self):
        self.salva('e', {self.nome(c, f): {(0, 0): 3.} for c in range(self.N) for f in ('attn_output', 'ssm_out')})
        par = {self.nome(1), self.nome(6, 'ssm_out')}
        self.regra = {'p': lambda ed: par <= ed, 'ja certa': lambda ed: True}
        R = self.roda('edit_bisect', {'edicao': 'salva:e', 'perguntas': 'p | ouro\nja certa | ouro', 'limite': 60})
        self.assertEqual((self.m.MT_JOB['edit_bisect']['erro'], R['alvo'], {R['pecas'][i] for i in R['achou']}, R['minimo'], R['frase']), ('', [0], par, True, 'achou'))
        self.assertEqual([p['tem'] for p in R['passos'] if p['papel'] == 'sem elas'], [0])
        self.assertEqual(len([p for p in R['passos'] if p['papel'] == 'sorteio']), 3)
        self.limpo()

    def test_pecas_sem_efeito_param_cedo(self):
        self.salva('e', {self.nome(c): {(0, 0): 3.} for c in range(4)})
        self.regra = {'p': lambda ed: False}
        R = self.roda('edit_bisect', {'edicao': 'salva:e', 'perguntas': 'p | ouro'})
        self.assertEqual((R['frase'], len(R['passos'])), ('sem efeito', 3))
        self.limpo()

    # ---- tensor map
    def test_mapa_diz_por_que_nao(self):
        self.s.est['colados'], self.s.est['fichas'] = [self.nome(0)], [self.nome(1)]
        self.s.mem.gravar(self.s.ende[self.nome(2)], b'\1' * 8)
        self.s.marcar(self.nome(2), 'x')
        d = self.m.tensor_map_r_estado(self.s, {})
        f = {x['familia']: {p[0]: p for p in x['pecas']} for x in d['familias']}
        self.assertEqual([f['attn_output.weight'][c][1:3] for c in (0, 1, 2, 3)], [['livre', 'vizinha'], ['livre', 'ficha'], ['mexida', 'direto'], ['livre', 'direto']])
        self.assertEqual((f['ffn_gate_inp.weight'][0][1], f['hc_attn_down_inject.weight'][0][1], f['per_layer_token_embd.weight'][-1][1]), ('convertida', 'dividida', 'disco'))
        self.assertEqual((d['camadas'], d['sobrepostos']), (self.N, []))
        self.s.ende[self.nome(5)] = self.s.ende[self.nome(4)] + 8
        self.assertEqual(self.m._mt_sobrepostos(self.s), [[self.nome(4), self.nome(5)], [self.nome(5), self.nome(4, 'ssm_out')]])

    def test_confere_amostra_e_byte_a_byte(self):
        n = self.nome(3)
        self.s.mem.b[self.s.ende[n]] ^= 1
        for inteiro in (False, True):
            self.m.tensor_map_r_conferir(None, {'alvo': 'tudo', 'inteiro': inteiro})
            self.espera()
            r = self.m.MT_RES['tensor_map']
            self.assertEqual((len(r['itens']), [k for k, v in r['itens'].items() if v]), (len(self.s.ende), [n]))
        self.m.tensor_map_r_conferir(None, {'alvo': 'ssm_out.weight'})
        self.espera()
        self.assertEqual(len(self.m.MT_RES['tensor_map']['itens']), self.N)
        self.s.inicio = '2'                                                 # another model load: the old check no longer counts
        self.assertEqual(self.m.tensor_map_r_estado(self.s, {})['conferencia'], {})

    # ---- palavras
    def arquivo_de_palavras(self):
        """600 words in 64 coordinates, with a common part. Set a0..a11 around a center; "ouro" lives in coordinate 7."""
        rng, n, d = np.random.default_rng(2), 600, 64
        X = rng.standard_normal((n, d)).astype('f4')
        X[:16] += 1.5 * rng.standard_normal(d)
        X[20], X[21] = 0, 1e-6
        X[20, 7] = -8
        X += rng.standard_normal(d) * 3
        w = [' a%d' % i for i in range(16)] + [' w%d' % i for i in range(16, n)]
        w[20] = ' ouro'
        arq = os.path.join(self.pasta, 'pal.bin')
        X.astype('<f4').tofile(arq)
        self.poe(self.pasta + '/v.json', [[i, x, x, 'normal'] for i, x in enumerate(w)])
        self.poe(self.pasta + '/t.json', {str(k): ['w%d' % i for i in range(k, k + 12)] for k in range(100, 220, 12)})
        t = {'dims': [d, n], 'tipo': 'F32', 'arq': arq, 'pos': 0, 'bytes': n * d * 4, 'n': n * d}
        p = patch.object(tabs, '_insp_pesos', lambda a: {'output.weight': t, 'token_embd.weight': t})
        p.start()
        self.addCleanup(p.stop)

    def linha_final(self, fn, *a):
        import contextlib
        import io
        f = io.StringIO()
        with contextlib.redirect_stdout(f):
            fn(*a)
        return json.loads(f.getvalue().strip().split('\n')[-1])

    def test_conjunto_de_palavras(self):
        self.arquivo_de_palavras()
        r = self.linha_final(self.m._mt_conjunto, 'x', self.pasta + '/v.json', self.pasta + '/t.json', self.pasta + '/p', 'saida', json.dumps(['a%d' % i for i in range(12)] + ['w300', 'nada', 'w21']))
        self.assertEqual(r['fora'], ['nada', 'w21'])                       # does not exist; and the one with an empty vector
        c = {w: x for w, _, x, _, _ in r['palavras']}
        self.assertLess(c['w300'], min(c['a%d' % i] for i in range(12)))
        self.assertEqual({w for w, _, _ in r['perto'][:4]}, {' a12', ' a13', ' a14', ' a15'})
        self.assertEqual(len(r['fios']), len(r['palavras']) - 1)
        with self.assertRaises(SystemExit):
            self.m._mt_conjunto('x', self.pasta + '/v.json', self.pasta + '/t.json', self.pasta + '/p', 'saida', '["a1", "nada"]')

    def test_regra_do_limiar(self):
        r = {'palavras': [0] * 9, 'coesao': .2, 'limiar': .15}
        self.assertTrue(self.m._mt_leitura_do_conjunto(r, 'saida', 'Qwen4-35B')['dois'])
        self.assertFalse(self.m._mt_leitura_do_conjunto(dict(r, limiar=.22), 'saida', 'Qwen4-35B')['dois'])
        self.assertIsNone(self.m._mt_leitura_do_conjunto(r, 'saida', 'phi-4')['esperado'])
        C = np.full((5, 5), .1)
        C[:4, :4] = .6
        np.fill_diagonal(C, 1)
        self.assertEqual((self.m._mt_liga(C), self.m._mt_liga(C, 1)), (.6, .1))
        self.assertEqual(sorted(f[2] for f in self.m._mt_fios(C)), [.1, .6, .6, .6])

    def test_coordenadas_e_palavras(self):
        self.arquivo_de_palavras()
        self.m._mt_coordenadas('x', self.pasta + '/v.json', self.pasta + '/mt/palavras/M')
        l = self.le(self.pasta + '/mt/palavras/M/coordenadas.json')['lados']['saida']
        it = {(x[0], x[1]): x for x in l['itens']}
        self.assertEqual((len(l['itens']), it[7, '-'][4][0]), (128, [20, ' ouro']))
        self.assertTrue(it[7, '-'][2] > l['corte'] and it[7, '-'][3] > 80 and l['passam'] < 20)
        with patch.object(tabs, '_insp_pronto', lambda q: 'M'), patch.object(tabs, '_insp_modelos', lambda: {'M': {'id': 'x'}}), patch.object(tabs, '_insp_palavra', lambda n, p: [int(p), ' ouro', ' ouro', 'normal']):
            r = self.m.coord_tokens_r_palavra(None, {'palavra': '20', 'lado': 'saida'})
            self.assertEqual(r['itens'][0][:2], [7, '-'])
            self.assertAlmostEqual(r['itens'][0][2], it[7, '-'][3], 1)
            self.recusa(lambda: self.m.coord_tokens_r_palavra(None, {'palavra': '21', 'lado': 'saida'}), 'quase vazio')
            self.recusa(lambda: self.m.coord_tokens_r_palavra(None, {'palavra': '20', 'lado': '../x'}), 'primeiro')


class _LeitorDeBrinquedo:
    """In place of the layer reader: the deviation direction is known and the score rises when the tensors that matter stop writing in it."""
    def __init__(self, t):
        self.t, self.camadas = t, t.N

    def pede(self, cmd, **q):
        if self.t.para_no_pulso and cmd == 'placar':
            tabs.PARAR.set()
            model_tabs.MT_PARA.set()
        if tabs.PARAR.is_set():
            raise tabs.Parado()
        if cmd == 'caminho':
            return {'palavras': [{'i': i, 'p': f'p{i}', 'chance': .01 if i == 2 else .9, 'ln': -6. if i == 2 else -.1} for i in range(5)]}
        if cmd == 'direcao':
            np.save(q['arquivo'], self.t.V * 3)
            return {'separa': 1, 'distancia': [.5] * self.t.N}
        if cmd == 'placar':
            return {'ln': [-6 + 1.5 * sum(self.t.virou(n) for n in self.t.precisa)] + [-.1] * (len(q['palavras']) - 1)}
        raise RuntimeError('sem mapa')

    def fecha(self):
        pass


class Corrigir(Metodos):
    """The whole tool with a toy model: the real Pulse, fake weights."""
    P = 'Quem foi?'

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(8)
        self.V = rng.standard_normal((self.N, 12)).astype('f4')
        self.V /= np.linalg.norm(self.V, axis=1, keepdims=True)
        self.precisa, self.para_no_pulso = [self.nome(3), self.nome(4, 'ssm_out')], False
        self.m.MT_JOB['fix_answer'].update(rodando=False, passo='', pct=0, erro='', fim='')
        self.m.MT_RES['fix_answer'] = {}
        for alvo, k, v in ((tabs, 'Leitor', lambda *a, **k: _LeitorDeBrinquedo(self)), (tabs, 'CASO', {}), (tabs, 'BASE', {}), (srv, '_pedir', self.chat)):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        tabs.PARAR.clear()
        tabs.pulse_JOB.update(rodando=False)
        firme = lambda ed: all(self.virou(n) > 1.5 for n in self.precisa)
        self.regra = {self.P: firme, 'jeito 1': firme, 'jeito 2': firme, 'jeito 3': firme, 'em outro idioma': lambda ed: True,
                      'g1': lambda ed: 'azul', 'g2': lambda ed: 'azul', 'g3': lambda ed: 'azul', 'g4': lambda ed: 'verde'}
        self.q = {'pergunta': self.P, 'certa': 'Foi o ouro.', 'acerto': 'ouro', 'erro': 'chumbo', 'formas': 'jeito 1\njeito 2\njeito 3\nem outro idioma', 'guardas': 'g1 | azul\ng2 | azul\ng3 | azul\ng4 | azul'}

    def virou(self, n):
        """0 = the tensor writes in the deviation direction as in the original; 1 = nothing; 2 = inverted."""
        t, e = self.s.tensores[n], self.s.ende[n]
        v = self.V[int(n.split('.')[1])]
        le = lambda b: v @ pv.para_numeros(t['tipo'], b).reshape(12, 32)
        a, b = le(pv.amostra_disco(t, 0, t['bytes'])), le(bytes(self.s.mem.b[e:e + t['bytes']]))
        return 1 - float(a @ b / (a @ a))

    def chat(self, texto, n):
        self.vezes += 1
        if self.quebra and self.vezes > self.quebra:
            raise OSError('o motor caiu')
        r = self.regra[texto]({x for x in self.s.ende if self.mexida(x)})
        return {'choices': [{'message': {'content': r if isinstance(r, str) else 'ouro' if r else 'chumbo'}}]}

    def corrige(self, **k):
        self.m.fix_answer_r_iniciar(None, dict(self.q, **k))
        self.espera()
        self.limpo()
        self.assertFalse(tabs.pulse_JOB['rodando'] or tabs.pulse_FORA)
        return self.m.MT_RES['fix_answer']

    def nada_salvo(self, R, etapa, *trechos):
        self.assertEqual((self.m.MT_JOB['fix_answer']['erro'], R['etapas'][etapa]['estado'], R.get('salva')), ('', 'nao', None))
        self.assertEqual(glob.glob(self.pasta + '/edicoes/*'), [])
        for t in trechos:
            self.assertIn(t, R['motivo'])

    def test_do_erro_a_edicao_salva(self):
        R = self.corrige()
        self.assertEqual((self.m.MT_JOB['fix_answer']['erro'], R.get('motivo'), R.get('vale')), ('', None, 'geral'))
        self.assertEqual({k: v['estado'] for k, v in R['etapas'].items()}, dict.fromkeys(self.m.FX_ETAPAS, 'ok'))
        self.assertEqual((set(R['pecas']), R['minimo']), (set(self.precisa), True))                 # only the tensors the effect needs
        self.assertGreater(len(R['do_pulso']), 2)
        v = R['prova']
        self.assertEqual((v['certas'], v['formas'], v['perdeu'], v['acaso'], v['sorteios']), (2, 2, [], 0, 10))
        self.assertEqual({p['p']: p.get('uso') for p in R['perguntas'][1:]}, {'jeito 1': 'prova', 'jeito 2': 'busca', 'jeito 3': 'prova', 'em outro idioma': 'busca', 'g1': 'prova', 'g2': 'busca', 'g3': 'prova', 'g4': 'fora'})
        self.assertFalse(R.get('aviso'))
        srv.a_carregar(self.s, {'nome': R['salva']['nome']})                                       # the saved edit, turned on by the Weight editor, really fixes it
        self.assertEqual(self.chat(self.P, 9)['choices'][0]['message']['content'], 'ouro')
        self.assertEqual(set(self.s.est['editados']), set(self.precisa))

    def test_a_busca_nao_ve_as_perguntas_da_prova(self):
        vistas = []
        anota = lambda *a: vistas.append(set(tabs.CASO['conferir'])) or roda(*a)
        roda = tabs._pulse_roda
        with patch.object(tabs, '_pulse_roda', anota):
            self.corrige()
        self.assertEqual(vistas, [{'jeito 2', 'g2', 'em outro idioma'}])

    def test_so_para_este_jeito(self):
        self.regra.update({'jeito 1': lambda ed: False, 'jeito 3': lambda ed: False})
        R = self.corrige()
        self.assertEqual((R['vale'], R['prova']['certas']), ('so esta', 0))
        self.assertTrue(R['salva'])

    def test_recusas_antes_de_mexer(self):
        self.nada_salvo(self.corrige(formas='jeito 1\njeito 2'), 'sabe', 'não cria conhecimento')
        self.nada_salvo(self.corrige(guardas='g1 | azul\ng4 | azul'), 'sabe', 'menos de duas')
        z = iter(range(99))
        self.regra[self.P] = lambda ed: f'chumbo {next(z)}'
        self.nada_salvo(self.corrige(), 'sabe', 'duas respostas diferentes')
        self.regra[self.P] = lambda ed: True
        self.nada_salvo(self.corrige(), 'sabe', 'já acerta')

    def test_pergunta_por_um_fio(self):
        self.regra[self.P] = bool                                                                  # qualquer mudanca vira a resposta
        self.nada_salvo(self.corrige(), 'fragil', 'por um fio')

    def test_pulso_nao_acha(self):
        self.regra[self.P] = lambda ed: False
        self.nada_salvo(self.corrige(), 'achar', 'não achou')

    def test_estrago_que_so_a_prova_ve(self):
        a = self.precisa[0]
        self.regra['g3'] = lambda ed: 'cinza' if a in ed else 'azul'
        R = self.corrige()
        self.nada_salvo(R, 'provar', 'estraga: g3')
        self.assertEqual(R['prova']['sorteios'], 0)

    def test_estrago_visto_na_busca(self):
        a = self.precisa[0]
        self.regra['g2'] = lambda ed: 'cinza' if a in ed else 'azul'
        R = self.corrige()
        self.assertIn(R['etapas'].get('enxugar', R['etapas']['achar'])['estado'], ('nao',))
        self.assertFalse(R.get('salva'))

    def test_acaso_que_tambem_acerta(self):
        """Outside the range tested in `fragil`, any change to the two tensors together solves it: the proof has to catch that."""
        so = set(self.precisa)
        self.regra[self.P] = lambda ed: ed == so or all(self.virou(n) > 1.5 for n in self.precisa)
        self.nada_salvo(self.corrige(), 'provar', 'Direções aleatórias também')

    def test_regra_da_decisao(self):
        d = lambda **k: self.m._fx_decide({'perguntas': [{'p': 'a'}, {'p': 'b'}], 'prova': dict(dict(principal=True, perdeu=[], acaso=0, sorteios=10, formas=4, certas=2, acaso_formas=[0, 1]), **k)})[0]
        self.assertEqual([d(), d(certas=1), d(acaso_formas=[2]), d(formas=0, certas=0), d(formas=1, certas=1), d(acaso=1), d(perdeu=[1]), d(principal=False)], ['geral', 'so esta', 'so esta', 'so esta', 'so esta', '', '', ''])

    def test_para_no_pulso_e_devolve(self):
        self.para_no_pulso = True
        R = self.corrige()
        self.assertEqual((R['parada'], R['etapas']['achar']['estado'], R.get('salva'), self.m.MT_JOB['fix_answer']['erro']), (True, 'parou', None, ''))

    def test_motor_cai_em_cada_etapa(self):
        R = self.corrige()
        total, vistas = self.vezes, set()
        for n in range(3, total, max(1, total // 14)):
            self.vezes, self.quebra = 0, n
            R = self.corrige()
            k = list(R['etapas'])[-1]
            vistas.add(k)
            self.assertEqual((R['etapas'][k]['estado'], 'o motor caiu' in self.m.MT_JOB['fix_answer']['erro']), ('erro', True))
        self.assertGreaterEqual(len(vistas), 4)

    def test_arquivo_salvo_errado_e_apagado(self):
        with patch.object(self.m, '_mt_por_blocos', lambda t, base, d, x: base):
            R = self.corrige()
        self.assertIn('não refaz', self.m.MT_JOB['fix_answer']['erro'])
        self.assertEqual(([], None), (glob.glob(self.pasta + '/edicoes/*'), R.get('salva')))

    def test_lista_de_evitar_fica_de_fora(self):
        fora = self.nome(3, 'ssm_out')
        self.poe(self.m.MT_EVITAR, {fora: 'cai'})
        mexidas = set()
        self.regra['jeito 2'] = lambda ed: mexidas.update(ed) or all(self.virou(n) > 1.5 for n in self.precisa)
        R = self.corrige()
        self.assertTrue(R['salva'] and mexidas and fora not in mexidas | set(R['do_pulso']))

    def test_pedido_recusado(self):
        for k, t in (({'acerto': ''}, 'só aparece'), ({'acerto': 'prata'}, 'não tem a palavra'), ({'formas': 'uma'}, '2 a 8'), ({'guardas': 'g1\ng2'}, 'Falta a palavra'),
                     ({'formas': 'foi o ouro?\nx'}, 'já está na pergunta')):
            self.recusa(lambda: self.m.fix_answer_r_iniciar(None, dict(self.q, **k)), t)
        self.assertIsNone(pv.DONO)

    def test_edicao_ligada_nao_comeca(self):
        self.s.est['editados'][self.nome(1)] = ['ligada']
        self.recusa(lambda: self.m.fix_answer_r_iniciar(None, self.q), 'Restaurar tudo')
        self.assertEqual((self.vezes, pv.DONO), (0, None))


for _n in [n for n in dir(Metodos) if n.startswith('test_')]:        # those of the parent class already run there
    setattr(Corrigir, _n, None)


class MapaDeEstrago(Metodos):
    """The tab without a model and without a live panel: files from the 26/12 run as a sample, a fake program in place of the real one; and the real one on a toy model."""
    AMOSTRA = os.path.join(srv.AQUI, 'damage_map', 'samples')

    def setUp(self):
        super().setUp()
        self.dm, self.obreiro, self.lancou, self.vivo_de_verdade = self.pasta + '/dm', None, [], self.m._dm_vivo
        shutil.copytree(os.path.join(srv.AQUI, 'damage_map', 'batteries'), self.dm + '/batteries')
        for k, v in (('damage_map_SRV', srv), ('DM_PASTA', self.dm), ('_dm_lanca', self.lanca), ('_dm_vivo', self.vivo), ('DM_ESPERA', 20)):
            p = patch.object(self.m, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.mata)
        self.q = {'bateria': 'aritmetica', 'referencia': 'geral-tres-temas', 'tipos': ['attn_output.weight', 'nao_existe.weight'], 'pecas': 'blk.2.ssm_out.weight', 'familias': ['zero', 'noise'],
                  'defeitos': '12', 'trabalho': '90', 'descanso': '45', 'evitar': 'blk.3.*'}

    # ---- the fake program: stays up until told to quit
    def lanca(self, pasta, p):
        self.lancou.append((pasta, p))
        self.obreiro = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])

    def vivo(self, pasta):
        o = self.obreiro
        return o.pid if o and self.lancou and self.lancou[-1][0] == pasta and o.poll() is None else None

    def mata(self):
        if self.obreiro and self.obreiro.poll() is None:
            self.obreiro.kill()
        if self.obreiro:
            self.obreiro.wait(10)

    def amostra(self, a):
        return self.le(os.path.join(self.AMOSTRA, a))

    def rodada(self, i, arquivos=(), **pedido):
        d = os.path.join(self.dm, 'runs', i)
        self.poe(d + '/pedido.json', dict({'modelo': os.path.basename(self.s.modelo), 'inicio': 1000., 'descanso': 45, 'evitar': [], 'alvos': ['blk.*.attn_output.weight'], 'familias': ['zero'], 'niveis': [], 'defeitos': 96}, **pedido))
        self.poe(d + '/reference.json', self.le(self.dm + '/batteries/geral-tres-temas.json'))
        for de, para in arquivos:
            shutil.copy(os.path.join(self.AMOSTRA, de), os.path.join(d, para))
        return d

    # ---- map and verdict
    @unittest.skipUnless(os.path.isdir(AMOSTRA), 'needs damage_map/samples')
    def test_mapa_do_relatorio_de_verdade(self):
        rep = self.amostra('report.json')
        M = self.m._dm_mapa(rep['mutants'], rep['reference'])
        self.assertEqual((M['camadas'], len(M['defeitos']), M['sem_mudar']), (list(range(40)), 93, 0))
        ruins = {(t, c): n for t, l in M['celulas'].items() for c, n in l.items() if n}
        self.assertEqual(ruins, {('ffn_gate_exps.weight', 6): 1, ('ffn_gate_exps.weight', 34): 1, ('attn_q.weight', 31): 1, ('attn_output.weight', 27): 4, ('attn_output.weight', 31): 3})
        self.assertEqual((M['celulas']['attn_output.weight'][35], [d['familia'] for d in M['defeitos'] if d['tensor'] == 'blk.35.attn_output.weight']), (0, ['zero']))      # tested before the crash; the rest was left out
        self.assertNotIn(36, M['celulas']['attn_output.weight'])                                    # not tested is different from nothing broke
        self.assertEqual(sum(len(l) for l in M['celulas'].values()), len({m['tensor'] for m in rep['mutants']}))
        a, b = M['defeitos'][:2]
        self.assertEqual([(d['tensor'], d['familia'], d['nivel'], len(d['quebrou']), d['avisou']) for d in (a, b)], [('blk.27.attn_output.weight', 'noise', 3.0, 4, True), ('blk.31.attn_output.weight', 'zero', 0, 3, True)])
        self.assertEqual({M['perguntas'][i]['grupo'] for i in a['quebrou'] + b['quebrou']}, {'aritmetica'})

    @unittest.skipUnless(os.path.isdir(AMOSTRA), 'needs damage_map/samples')
    def test_mapa_do_arquivo_parcial(self):
        M = self.m._dm_mapa(self.amostra('partial-48-of-96.json')['mutants'], self.amostra('report.json')['reference'])
        self.assertEqual((len(M['defeitos']), sum(bool(d['quebrou']) for d in M['defeitos'])), (48, 3))
        self.assertEqual(M['celulas']['attn_q.weight'][31], 1)

    def test_pior_defeito_do_tensor_e_defeito_que_nao_mudou_byte(self):
        base = {'tensor': 'blk.1.a.weight', 'kind': 'a.weight', 'layer': 1, 'family': 'noise', 'level': 1, 'alarm': False, 'battery_drop': 0}
        ms = [dict(base, reference_moves=[1, 1, 0], reference_drop=2, **{'class': 'missed'}), dict(base, reference_moves=[0, 1, -1], reference_drop=0, **{'class': 'no degradation shown'}),
              dict(base, tensor='blk.2.a.weight', layer=2, **{'class': 'vanished'}), dict(base, tensor='output.weight', kind='output.weight', layer=None, reference_moves=[0, 0, 0], reference_drop=0, **{'class': 'no degradation shown'})]
        M = self.m._dm_mapa(ms, [{'prompt': x} for x in 'abc'])
        self.assertEqual((M['celulas'], M['camadas'], M['sem_mudar']), ({'a.weight': {1: 2}, 'output.weight': {-1: 0}}, [-1, 0, 1], 1))
        self.assertEqual([d['conta'] for d in M['defeitos']], [True, False, False])

    @unittest.skipUnless(os.path.isdir(AMOSTRA), 'needs damage_map/samples')
    def test_veredito_igual_ao_do_programa(self):
        rep = self.amostra('report.json')
        V = self.m._dm_veredito(rep)
        self.assertEqual((V['palavra'], V['placar']['caught'], V['placar']['degraded'], V['alarme_falso'], V['iguais'], V['fora']['defeitos'], len(V['fora']['tensores'])), ('parcial', 3, 5, 0, 4, 3, 2))
        self.assertEqual([round(100 * x) for x in (V['acaso']['media'], V['acaso']['menor'], V['acaso']['maior'], V['justo']['acaso'], V['justo']['sua'])], [54, 0, 100, 43, 69])      # the text the program wrote on 26/12
        self.assertEqual([(g['grupo'], g['quebras'], g['na_bateria']) for g in V['cegos']], [('conhecimento', 1, 0), ('linguagem', 1, 0)])
        poucos = self.m._dm_veredito(dict(rep, verdict='not enough degrading mutants to judge', controls=[]))
        self.assertEqual((poucos['palavra'], poucos['acaso'], poucos['justo']), ('sem', None, None))

    # ---- estado
    @unittest.skipUnless(os.path.isdir(AMOSTRA), 'needs damage_map/samples')
    def test_estado_vazio_pronto_e_sem_esperar_a_trava(self):
        srv.TRAVA.acquire()                                                                         # a large tensor loading: the screen must not freeze
        try:
            r = self.m.damage_map_r_estado(None, {})
            self.assertEqual((r['rodada'], r['rodadas'], r['viva']), (None, [], None))
            self.assertEqual([(t['tipo'], t['camadas'], t['so_zero']) for t in r['tipos']], [('attn_output.weight', 8, False), ('ssm_out.weight', 8, False)])
            self.assertEqual([(b['nome'], b['perguntas']) for b in r['baterias']], [('aritmetica', 8), ('geral-tres-temas', 24)])
            self.assertEqual(r['padrao']['evitar'], [])
            self.rodada('a', [('report.json', 'report.json')], inicio=5.)
            self.rodada('b', [('report.json', 'report.json')], inicio=9.)
            r = self.m.damage_map_r_estado(None, {})
            self.assertEqual((r['rodada']['id'], r['rodada']['situacao'], r['rodada']['veredito']['palavra'], [x['id'] for x in r['rodadas']]), ('b', 'pronta', 'parcial', ['b', 'a']))
            self.assertEqual(self.m.damage_map_r_estado(None, {'id': 'a'})['rodada']['id'], 'a')
            json.dumps(r)
        finally:
            srv.TRAVA.release()

    @unittest.skipUnless(os.path.isdir(AMOSTRA), 'needs damage_map/samples')
    def test_andamento(self):
        d = self.rodada('r', [('partial-48-of-96.json', 'report.partial.json'), ('worker.log', 'worker.log')], inicio_parte=time.time() - 30)
        self.lancou.append((d, {}))
        self.obreiro = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        r = self.m.damage_map_r_estado(None, {})
        a = r['rodada']['andamento']
        self.assertEqual((r['viva'], a['feitos'], a['total'], a['fase'], a['erro']), ('r', 48, 96, 'descansando', ''))
        self.assertTrue(40 <= a['falta_descanso'] <= 45 and 29 <= a['segundos'] <= 40)
        os.utime(d + '/worker.log', (time.time() - 60,) * 2)                                         # the rest period is over
        self.assertEqual(self.m._dm_andamento(d, {'descanso': 45})['fase'], 'medindo')
        with open(d + '/worker.log', 'a', encoding='utf-8') as f:
            f.write('\n== outra partida\n96 mutants, up to 3232 questions.\n3 planned mutants left out (--skip).\nTraceback\nurllib.error.URLError: caiu\n')
        a = self.m._dm_andamento(d, {'descanso': 45})
        self.assertEqual((a['total'], a['erro']), (93, 'urllib.error.URLError: caiu'))
        self.mata()
        self.assertEqual(self.m.damage_map_r_estado(None, {})['rodada']['situacao'], 'parada')

    # ---- comecar
    def test_comeca_e_guarda_o_pedido(self):
        r = self.m.damage_map_r_iniciar(None, self.q)
        pasta, p = self.lancou[0]
        self.assertEqual((os.path.basename(pasta), p['alvos'], p['evitar'], p['niveis'], p['defeitos']), (r['id'], ['blk.*.attn_output.weight', 'blk.2.ssm_out.weight'], ['blk.3.*'], ['noise=0.3,1,3'], 12))
        self.assertRegex(r['id'], r'^\d{4}-\d\d-\d\d-\d{6}-[a-z0-9-]+$')
        self.assertEqual((len(self.le(pasta + '/battery.json')), len(self.le(pasta + '/reference.json'))), (8, 24))
        self.recusa(lambda: self.m.damage_map_r_iniciar(None, self.q), 'Já há uma rodada')
        self.assertEqual(len(self.lancou), 1)

    def test_recusas_antes_de_criar_a_pasta(self):
        for k, t in (({'familias': []}, 'ao menos um jeito'), ({'tipos': [], 'pecas': ''}, 'Nenhum tensor'), ({'evitar': '*'}, 'não tocar'), ({'pecas': '--engine'}, 'não é um nome'), ({'pecas': '$(x)'}, 'não é um nome'),
                     ({'defeitos': 'x'}, 'de 1 a 2000'), ({'descanso': '0'}, 'Segundos de descanso'), ({'bateria': '../aritmetica'}, 'não está guardada'), ({'referencia': ''}, 'não está guardada')):
            self.recusa(lambda: self.m.damage_map_r_iniciar(None, dict(self.q, **k)), t)
        self.poe(self.dm + '/batteries/estragada.json', [{'prompt': 'sem resposta'}])
        self.recusa(lambda: self.m.damage_map_r_iniciar(None, dict(self.q, bateria='estragada')), 'expect')
        self.assertEqual((self.lancou, os.path.exists(self.dm + '/runs')), ([], False))

    def test_nao_entra_por_cima_de_ninguem(self):
        self.s.est['editados'][self.nome(1)] = ['ligada']
        self.recusa(lambda: self.m.damage_map_r_iniciar(None, self.q), 'Restaurar tudo')
        self.s.est['editados'].clear()
        pv.pegar('Outra aba', 'medindo')
        self.recusa(lambda: self.m.damage_map_r_iniciar(None, self.q), 'Outra aba')
        self.assertEqual(self.lancou, [])
        pv.DONO = None

    def test_o_que_deixa_edicao_e_so_do_dono(self):
        so, sem = set(), set()
        self.m.damage_map_ligar(SimpleNamespace(SEM_TRAVA=sem, SO_DONO=so))
        self.assertEqual((so, sem), ({'damage_map_iniciar', 'damage_map_parar', 'damage_map_bateria'}, set(self.m.damage_map_rotas())))
        with patch.object(sandbox, 'LOCAIS', {'127.0.0.1'}), patch.object(sandbox, '_chave', lambda: 'k'), patch.object(srv, 'SO_DONO', so):
            self.assertIn('owner-only', sandbox.autoriza('damage_map_iniciar', {}, '127.0.0.1', {}))
            self.assertIsNone(sandbox.autoriza('damage_map_iniciar', {}, '127.0.0.1', {'X-Pesos-Dono': 'k'}))
            self.assertIsNone(sandbox.autoriza('damage_map_estado', {}, '127.0.0.1', {}))

    @unittest.skipUnless(os.path.isdir(AMOSTRA), 'needs damage_map/samples')
    def test_continuar(self):
        d = self.rodada('r', [('partial-48-of-96.json', 'report.partial.json')], parada=True)
        self.recusa(lambda: self.m.damage_map_r_iniciar(None, dict(self.q, continuar='nao-ha')), 'não está parada')
        self.m.damage_map_r_iniciar(None, dict(self.q, continuar='r', evitar='blk.5.*'))
        pasta, p = self.lancou[0]
        self.assertEqual((pasta, p['defeitos'], p['alvos'], p['evitar'], p['parada']), (os.path.join(self.dm, 'runs', 'r'), 96, ['blk.*.attn_output.weight'], ['blk.5.*'], False))      # only do-not-touch and pace change
        self.assertEqual(len(self.le(d + '/report.partial.json')['mutants']), 48)
        self.mata()
        self.rodada('outro', [('partial-48-of-96.json', 'report.partial.json')], modelo='outro.gguf')
        self.recusa(lambda: self.m.damage_map_r_iniciar(None, dict(self.q, continuar='outro')), 'é do modelo outro.gguf')

    @unittest.skipUnless(os.path.isdir(AMOSTRA), 'needs damage_map/samples')
    def test_queda_da_maquina_vale_o_arquivo_mais_completo(self):
        d = self.rodada('r', [('partial-48-of-96.json', 'report.partial.json.tmp')])
        self.poe(d + '/report.partial.json', {'mutants': []})
        self.m._dm_salvo_melhor(d)
        self.assertEqual(len(self.le(d + '/report.partial.json')['mutants']), 48)
        with open(d + '/report.partial.json.tmp', 'w') as f:
            f.write('{"mutants": [')                                                                # half-finished write: does not count
        self.m._dm_salvo_melhor(d)
        self.assertEqual(len(self.le(d + '/report.partial.json')['mutants']), 48)

    def test_nao_comecou_nao_deixa_pasta(self):
        def falha(*a):
            pv.fim('O programa não começou: x')
        with patch.object(self.m, '_dm_lanca', falha):
            self.recusa(lambda: self.m.damage_map_r_iniciar(None, self.q), 'não começou')
        self.assertEqual(self.m._dm_rodadas(), [])

    # ---- parar
    def test_parar_com_tudo_devolvido(self):
        i = self.m.damage_map_r_iniciar(None, self.q)['id']
        r = self.m.damage_map_r_parar(None, {})
        self.assertEqual((r['ok'], r['terminou'], r['sobrou'], r['aviso'], self.obreiro.poll() is None), (True, True, [], '', False))
        self.assertTrue(self.le(os.path.join(self.dm, 'runs', i, 'pedido.json'))['parada'])
        self.assertFalse(srv.TRAVA.locked())
        self.recusa(lambda: self.m.damage_map_r_parar(None, {}), 'Nada em andamento')

    def test_parar_e_sobrar_peso_estragado(self):
        self.m.damage_map_r_iniciar(None, self.q)
        n = self.nome(4)
        self.s.est['editados'][n] = ['edicao carregada: lwkit_77']
        r = self.m.damage_map_r_parar(None, {})
        self.assertEqual((r['ok'], r['sobrou'], n in r['aviso'], 'Restaurar tudo' in r['aviso']), (False, [n], True, True))
        self.assertEqual(self.m.damage_map_r_estado(None, {})['sobrou'], [n])                       # a tela segue avisando
        self.s.est['editados'] = {n: ['celula [0,0,0] 1 -> 2']}
        e = self.m.damage_map_r_estado(None, {})
        self.assertEqual((e['sobrou'], e['editados']), ([], 1))                                     # an edit from another tab is not this one's fault

    def test_parar_nao_espera_para_sempre(self):
        self.m.damage_map_r_iniciar(None, self.q)
        with patch.object(self.m, 'DM_ESPERA', .3), patch.object(os, 'kill', lambda *a: None):
            r = self.m.damage_map_r_parar(None, {})
        self.assertEqual((r['terminou'], 'ainda está devolvendo' in r['aviso']), (False, True))

    # ---- baterias
    def test_baterias(self):
        r = self.m.damage_map_r_bateria(None, {'nome': 'Minha Bateria Rápida', 'texto': '{"prompt": "a", "expect": "b"}\n{"prompt": "c"}'})
        self.assertEqual((r['nome'], r['perguntas'], len(self.le(self.dm + '/batteries/minha-bateria-rapida.json'))), ('minha-bateria-rapida', 1, 2))
        for n, x, t in (('minha bateria rapida', '[{"prompt": "a", "expect": "b"}]', 'Já existe'), ('', '[]', 'nome'), ('n', '', 'vazia'), ('n', '[]', 'vazia'), ('n', '{oi', 'não é JSON'), ('n', '[1]', 'item 1'), ('n', '[{"prompt": "a", "expect": "b"}, {"expect": "b"}]', 'item 2'),
                        ('n', '[{"prompt": "a"}]', 'Nenhum item'), ('n', '[{"prompt": "a", "expect": ""}]', 'não serve'), ('n', '[{"prompt": "a", "expect": []}]', 'não serve'), ('n', '[{"prompt": "a", "expect": ["x", {}]}]', 'não serve')):
            self.recusa(lambda: self.m.damage_map_r_bateria(None, {'nome': n, 'texto': x}), t)
        self.assertEqual(self.m._dm_bateria_le('[{"prompt": "a", "expect": 7}]'), [{'prompt': 'a', 'expect': 7}])

    # ---- the real program, through the same worker.sh, on a toy model
    def brinquedo(self, pasta, p):
        """worker.sh as it goes to the machine, with only the engine swapped."""
        for a in ('eval_mutation.py', 'lwkit'):
            de, para = os.path.join(srv.AQUI, 'damage_map', a), os.path.join(self.dm, a)
            if not os.path.exists(para):
                (shutil.copytree if os.path.isdir(de) else shutil.copy)(de, para)
        toy = os.path.join(self.dm, 'toy.gguf')
        if not os.path.exists(toy):
            subprocess.run([sys.executable, '-B', '-c', 'import sys; sys.path.insert(0, sys.argv[1]); from lwkit import engines; engines.make_toy(sys.argv[2])', self.dm, toy], check=True)
        t = self.m._dm_comando(pasta, dict(p, alvos=['blk.*'], evitar=['blk.3.*']))
        self.assertIn('panel:recover', t)
        with open(os.path.join(pasta, 'worker.sh'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(t.replace('panel:recover', 'panel').replace('--engine panel', '--engine ' + 'toy:' + toy.replace('\\', '/')))
        self.lancou.append((pasta, p))
        self.obreiro = subprocess.Popen([shutil.which('sh') or '/bin/sh', os.path.join(pasta, 'worker.sh')], env=dict(os.environ, PYTHONUTF8='1'))

    def baterias_de_brinquedo(self):
        self.poe(self.dm + '/batteries/b.json', [{'prompt': x, 'expect': ['a', 'e', 'i', 'o', 'u'], 'group': 'g'} for x in ('egg', 'house')])
        self.poe(self.dm + '/batteries/r.json', [{'prompt': f'{x} {y}', 'expect': ['egg', 'house', 'paris', 'blue', 'seven', 'dog', 'red', 'four'], 'group': y} for x in ('egg', 'seven', 'london') for y in ('cat', 'green')])

    def test_programa_de_verdade_do_comeco_ao_fim(self):
        self.baterias_de_brinquedo()
        with patch.object(self.m, '_dm_lanca', self.brinquedo):
            i = self.m.damage_map_r_iniciar(None, dict(self.q, bateria='b', referencia='r', defeitos='8'))['id']
        self.obreiro.wait(90)
        pasta = os.path.join(self.dm, 'runs', i)
        log = open(pasta + '/worker.log', encoding='utf-8', errors='replace').read()
        r = self.m.damage_map_r_estado(None, {})['rodada']
        self.assertEqual((r['situacao'], r['relatorio']), ('pronta', True), log)
        self.assertEqual(sorted(x for x in os.listdir(pasta) if 'partial' in x or 'journal' in x), [], log)
        self.assertTrue(r['mapa']['celulas'] and all(3 not in l for l in r['mapa']['celulas'].values()))
        self.assertEqual(r['veredito']['defeitos'] + r['veredito']['fora']['defeitos'], 8)

    @unittest.skipUnless(os.path.isdir('/proc/self'), 'precisa de /proc e de sinais do Linux')
    def test_programa_de_verdade_parar_e_continuar(self):
        self.baterias_de_brinquedo()
        with patch.object(self.m, '_dm_lanca', self.brinquedo), patch.object(self.m, '_dm_vivo', self.vivo_de_verdade):
            q = dict(self.q, bateria='b', referencia='r', defeitos='20', trabalho='5', descanso='1')
            i = self.m.damage_map_r_iniciar(None, q)['id']
            pasta, t0 = os.path.join(self.dm, 'runs', i), time.time()
            pid = self.m._dm_vivo(pasta)
            self.assertTrue(pid and self.m._dm_vivo(self.dm + '/outra') is None)
            threading.Thread(target=self.obreiro.wait, daemon=True).start()                         # without this it would become a zombie (on the machine systemd reaps it)
            while not os.path.exists(pasta + '/report.partial.json') and self.m._dm_vivo(pasta) and time.time() - t0 < 60:
                time.sleep(.002)
            if self.m._dm_vivo(pasta):
                self.m.damage_map_r_parar(None, {})
                self.assertFalse(os.path.exists(pasta + '/report.journal'))
            if not os.path.exists(pasta + '/report.json'):                                          # stopped midway: continues from what it already measured
                antes = len(self.le(pasta + '/report.partial.json')['mutants'])
                self.m.damage_map_r_iniciar(None, dict(q, continuar=i))
                self.obreiro.wait(90)
                self.assertIn(f'Continuing: {antes} of', open(pasta + '/worker.log', encoding='utf-8').read())
            self.assertTrue(os.path.exists(pasta + '/report.json'), open(pasta + '/worker.log', encoding='utf-8').read())


for _n in [n for n in dir(Metodos) if n.startswith('test_')]:        # those of the parent class already run there
    setattr(MapaDeEstrago, _n, None)


class CompararReparar(Metodos):
    """Two toy GGUFs, the real compare program, and the copy into a fake memory holding the bytes of the loaded file."""
    AT, SS = 'blk.{}.attn_output.weight', 'blk.{}.ssm_out.weight'

    def setUp(self):
        import importlib.util
        super().setUp()
        sp = importlib.util.spec_from_file_location('kit_gguf', os.path.join(srv.AQUI, 'diff_repair', 'lwkit', 'gguf_io.py'))
        self.kit = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(self.kit)
        self.dr, self.obreiro, self.lancou, self.vivo_de_verdade, self.lanca_de_verdade, self.ligado_de_verdade = self.pasta + '/dr', None, [], self.m._dm_vivo, self.m._dr_lanca, self.m._dr_ligado
        shutil.copytree(os.path.join(srv.AQUI, 'diff_repair'), self.dr, ignore=shutil.ignore_patterns('runs', '__pycache__'))
        for k, v in (('diff_repair_SRV', srv), ('DR_PASTA', self.dr), ('_dr_lanca', self.lanca), ('_dm_vivo', self.vivo), ('DM_PASTA', self.pasta + '/dm'), ('_modelos', self.lista), ('_dr_ligado', lambda s: self.ligado)):
            p = patch.object(self.m, k, v)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(pv, 'nascimento', lambda pid: self.s.inicio if pid == self.s.pid else None)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.mata)
        self.m.DR_JOB.update(rodando=False, passo='', pct=0, erro='', fim='', tipo='', aviso='', pulados=[])
        self.m._DR_TABELAS.clear()
        self.poe(self.pasta + '/evitar.json', {self.SS.format(2): 'x'})
        self.poe(self.pasta + '/dm/batteries/b.json', [{'prompt': 'p1', 'expect': 'Ouro'}, {'prompt': 'p2', 'expect': ['zinco', 'ouro']}, {'prompt': 'solta'}])
        self.A, self.B = self.arquivos()
        self.arqs = [self.A, self.B]
        self.carrega(self.B)

    # ---- the two files
    def tensores(self):
        r = np.random.default_rng(7)
        t = {'token_embd.weight': (r.standard_normal((96, 64)), 'F32')}
        for c in range(4):
            t[self.AT.format(c)] = (r.standard_normal((120, 64)), 'F32')
            t[self.SS.format(c)] = (r.standard_normal((120, 64)), 'Q8_0')
        t['output.weight'] = (r.standard_normal((96, 64)), 'F32')
        return t

    def arquivos(self):
        t, r = self.tensores(), np.random.default_rng(8)
        m = dict(t)
        for c, f in ((0, .005), (1, .05), (2, .5)):                                                  # a single direction: small, medium and large
            x = t[self.AT.format(c)][0]
            d = np.outer(r.standard_normal(120), r.standard_normal(64))
            m[self.AT.format(c)] = (x + d * f * np.linalg.norm(x) / np.linalg.norm(d), 'F32')
        x = t[self.SS.format(1)][0].copy()
        x[5] = -x[5]                                                                                 # one row
        m[self.SS.format(1)] = (x, 'Q8_0')
        m[self.SS.format(2)] = (t[self.SS.format(2)][0] * .7, 'Q8_0')                                # differs, but is in do-not-touch
        m[self.SS.format(3)] = (t[self.SS.format(3)][0], 'F32')                                      # outro tipo
        m['output.weight'] = (t['output.weight'][0] + .02 * r.standard_normal((96, 64)), 'F32')      # espalhada, fora das camadas
        return self.kit.write_gguf(self.pasta + '/bom.gguf', t), self.kit.write_gguf(self.pasta + '/ruim.gguf', m)

    def lista(self):
        return [{'id': a, 'nome': os.path.basename(a)[:-5], 'gb': 0, 'tam': os.path.getsize(a)} for a in self.arqs]

    def carrega(self, *partes, pid=1):
        """The loaded model becomes this file: the memory with its bytes, everything clean."""
        s = self.s
        s.tensores, s.ende, dados = {n: t for p in partes for n, t in pv.ler_gguf(p).items()}, {}, b''
        for n, t in s.tensores.items():
            s.ende[n] = len(dados)
            dados += pv.amostra_disco(t, 0, t['bytes'])
        s.disco, s.modelo, s.pid, s.inicio = dados, partes[0], pid, str(pid)
        s.mem.b[:] = dados
        self.ligado = max(max(os.stat(p).st_mtime, os.stat(p).st_ctime) for p in partes)               # the engine started right after the last touch on the file
        time.sleep(.02)
        s.est = {'inicio': s.inicio, 'modelo': s.modelo, 'editados': {}, 'posse': {}, 'ende': s.ende}

    def mem(self, n):
        return self.s.mem.ler(self.s.ende[n], self.s.tensores[n]['bytes'])

    def mexida(self, n):
        return pv.difere(self.s, n) > 0

    def do_arquivo(self, arq, n):
        t = pv.ler_gguf(arq)[n]
        return pv.amostra_disco(t, 0, t['bytes'])

    # ---- the program, through the command line that goes in worker.sh
    def lanca(self, pasta, a, b=None):
        with open(os.path.join(pasta, 'worker.log'), 'wb') as log:
            self.obreiro = subprocess.Popen(self.m.shlex.split(self.m._dr_comando(pasta, a, b).splitlines()[-1])[1:], stdout=log, stderr=log, env=dict(os.environ, PYTHONUTF8='1'))
        self.lancou.append(pasta)

    def vivo(self, pasta):
        o = self.obreiro
        return o.pid if o and self.lancou and os.path.basename(self.lancou[-1]) == os.path.basename(pasta) and o.poll() is None else None

    def mata(self):
        if self.obreiro:
            if self.obreiro.poll() is None:
                self.obreiro.kill()
            self.obreiro.wait(10)

    def compara(self, a=None, b=None):
        r = self.m.diff_repair_r_comparar(None, {'original': a or self.A, 'modificado': b or self.B})
        if not r['guardada']:
            self.obreiro.wait(60)
        return r['id']

    def estado(self, **q):
        r = self.m.diff_repair_r_estado(None, q)
        json.dumps(r)                                                                                # has to fit in the route's JSON
        return r

    def linhas(self, **q):
        return {l['nome']: l for l in self.estado(**q)['rodada']['mapa']['linhas']}

    def acaba(self, erro=''):
        for _ in range(3000):
            if not self.m.DR_JOB['rodando']:
                break
            time.sleep(.005)
        self.espera()
        self.assertIn(erro, self.m.DR_JOB['erro']) if erro else self.assertEqual(self.m.DR_JOB['erro'], '')

    def faz(self, rota, q=None, erro=''):
        r = getattr(self.m, 'diff_repair_r_' + rota)(None, q or {})
        self.acaba(erro)
        return r

    COPIAVEIS = {'blk.0.attn_output.weight', 'blk.1.attn_output.weight', 'blk.2.attn_output.weight', 'blk.1.ssm_out.weight', 'output.weight'}

    # ---- comparar
    def test_programa_de_verdade_e_o_mapa(self):
        with open(self.pasta + '/ficou-igual', 'wb') as f:
            f.write(bytes(self.s.mem.b))
        self.assertIsNone(self.estado()['rodada'])
        i = self.compara()
        self.assertEqual(sorted(os.listdir(os.path.join(self.dr, 'runs', i))), ['pedido.json', 'plan.json', 'report.json', 'worker.log'])
        e = self.estado()
        r, L = e['rodada'], self.linhas()
        self.assertEqual((r['situacao'], r['carregado'], r['velha'], r['copiados'], r['faltam'], e['viva'], pv.DONO), ('pronta', 'modificado', False, 0, 5, None, None))
        self.assertEqual({n: (l['nivel'], l['forma']) for n, l in L.items()}, {self.AT.format(0): ('p', 'direcao'), self.AT.format(1): ('m', 'direcao'), self.AT.format(2): ('g', 'direcao'), self.SS.format(1): ('g', 'linhas'),
                                                                               self.SS.format(2): ('g', 'espalhada'), self.SS.format(3): ('x', ''), 'output.weight': ('m', 'espalhada')})
        self.assertAlmostEqual(L[self.AT.format(2)]['tam'], .5, 2)
        self.assertEqual((L[self.SS.format(1)]['linhas'], L['output.weight']['camada'], L[self.SS.format(3)]['tipos']), ([1, 120], -1, ['Q8_0', 'F32']))
        self.assertEqual({n: l['nao'] for n, l in L.items() if l['nao']}, {self.SS.format(2): 'está em “não tocar”', self.SS.format(3): 'o tipo é diferente nos dois arquivos'})
        M = r['mapa']
        self.assertEqual((M['camadas'], M['existe']), (4, {'attn_output.weight': [0, 1, 2, 3], 'ssm_out.weight': [0, 1, 2, 3]}))
        self.assertEqual((M['frase'], M['baixo'][-1]), ('7 de 10 tensores diferem, em 4 camadas.', '1 tensor difere e não pode ser copiado (tipo ou tamanho diferente nos dois arquivos).'))
        self.assertEqual((M['linhas'][0]['nome'] in (self.AT.format(2), self.SS.format(2)), M['linhas'][-1]['nome']), (True, self.SS.format(3)))      # from largest to smallest, the ones without a measurement last
        self.assertTrue(self.s.igual())
        # the same two files again: opens the stored one
        self.assertEqual((self.m.diff_repair_r_comparar(None, {'original': self.A, 'modificado': self.B}), len(self.lancou)), ({'ok': True, 'id': i, 'guardada': True}, 1))

    def test_arquivos_iguais(self):
        c = self.pasta + '/copia.gguf'
        shutil.copy(self.B, c)
        self.arqs.append(c)
        self.compara(self.B, c)
        r = self.estado()['rodada']
        self.assertEqual((r['mapa']['frase'], r['mapa']['linhas']), ('Os dois arquivos têm os mesmos pesos.', []))
        self.recusa(lambda: self.m.diff_repair_r_copiar(None, {'id': r['id'], 'tudo': 1}), 'Não sobrou tensor')
        self.recusa(lambda: self.m.diff_repair_r_salvar(None, {'id': r['id']}), 'Não há diferença')

    def test_frases(self):
        def rep(*ts, total=476):
            cheio = [dict({'type': 'F32', 'bytes': 4, 'dims': [2, 2]}, **t) for t in ts]
            return {'tensors': cheio + [{'name': f'z{k}', 'status': 'same'} for k in range(total - len(ts))]}, [self.m._dr_linha(t) for t in cheio]
        dif = lambda n, hint, d, s='changed': {'name': n, 'status': s, 'change': {'measured': True, 'relative': .1, 'delta_norm': d, 'elements_changed': 1, 'hint': hint}}
        f = lambda *a, **k: self.m._dr_frases(*rep(*a, **k))
        self.assertEqual(f(dif('blk.1.a', 'low rank', 3), dif('blk.1.b', 'few rows', 1), total=2476), ('2 de 2.476 tensores diferem, em 1 camada.', ['A maior parte da diferença tem a forma de uma direção só.']))
        self.assertEqual(f(dif('blk.1.a', 'few rows', 3)), ('1 de 476 tensores difere, em 1 camada.', ['A maior parte da diferença está em poucas linhas.']))
        self.assertEqual(f(dif('output.weight', 'spread over the tensor', 3)), ('1 de 476 tensores difere, fora das camadas.', ['A maior parte da diferença está espalhada pelos tensores.']))
        self.assertEqual(f(dif('blk.1.a', 'low rank', 1), dif('blk.2.a', 'few rows', 1))[1], [])       # tie: no shape takes the larger share
        so = f({'name': 'blk.1.a', 'status': 'only_in_base'}, {'name': 'blk.3.a', 'status': 'shape_differs', 'base_type': 'F32', 'variant_type': 'F32'})
        self.assertEqual(so, ('2 de 476 tensores diferem, em 2 camadas.', ['2 tensores diferem e não podem ser copiados (tipo ou tamanho diferente, ou só existe em um dos arquivos).']))
        self.assertEqual(self.m._dr_linha({'name': 'a', 'status': 'changed', 'type': 'IQ4_NL', 'bytes': 1, 'change': {'measured': False, 'note': 'x'}})['nivel'], 'n')
        self.assertEqual(self.m._dr_linha(dict(dif('a', 'low rank', 1), type='F32', bytes=1, change=dict(dif('a', 'x', 1)['change'], relative=None)))['nivel'], 'g')

    def test_qual_esta_carregado(self):
        self.compara()
        self.assertEqual(([m['carregado'] for m in self.estado()['modelos']], self.estado()['rodada']['carregado']), ([False, True], 'modificado'))
        self.carrega(self.A)
        self.assertEqual(self.estado()['rodada']['carregado'], 'original')
        outro = self.kit.write_gguf(self.pasta + '/outro.gguf', self.tensores())
        self.carrega(outro)
        r = self.estado()
        self.assertEqual((r['rodada']['carregado'], [m['nome'] for m in r['modelos'] if m['carregado']], r['rodada']['medidas']), (None, ['outro'], None))      # outside the known folders, but it is the one being served
        for rota, q in (('copiar', {'tudo': 1}), ('medir', {'bateria': 'b'}), ('salvar', {})):
            self.recusa(lambda: getattr(self.m, 'diff_repair_r_' + rota)(None, dict(q, id=r['rodada']['id'])), 'não é nenhum dos dois')
        with patch.object(srv, 'sessao', side_effect=SystemExit(1)):                                 # no engine running
            self.assertIsNone(self.estado()['rodada']['carregado'])

    def test_modelo_dividido(self):
        t, m = self.tensores(), self.kit.read_gguf(self.B)['tensors']
        nomes, partes = list(t), []
        for k in range(3):                                                                           # the first part has only the header, as in the real files
            partes.append(self.kit.write_gguf(f'{self.pasta}/div-0000{k + 1}-of-00003.gguf', {n: t[n] for n in (nomes[k - 1::2] if k else [])}, {'split.count': 3, 'split.no': k}))
        self.arqs.append(partes[0])
        self.carrega(*partes[1:])
        self.compara(partes[0], self.B)
        r = self.estado()['rodada']
        self.assertEqual((r['carregado'], len(r['mapa']['linhas']), len(m)), ('original', 7, 10))
        n = self.AT.format(2)
        self.faz('copiar', {'id': r['id'], 'tensor': n})
        self.assertEqual(self.mem(n), self.do_arquivo(self.B, n))
        os.utime(partes[2], (1, 1))                                                                  # touching any part invalidates it
        self.assertTrue(self.estado()['rodada']['velha'])
        import gc
        gc.collect()                                                                                 # pv.ler_gguf keeps the file open until garbage collection, and Windows does not delete an open file
        os.remove(partes[2])
        self.assertTrue(self.estado()['rodada']['velha'])
        self.recusa(lambda: self.m.diff_repair_r_comparar(None, {'original': partes[0], 'modificado': self.B}), 'não pôde ser lido', 'div-00003')

    def test_recusas_ao_comparar(self):
        c = lambda a, b: lambda: self.m.diff_repair_r_comparar(None, {'original': a, 'modificado': b})
        self.recusa(c('', self.B), 'Escolha o arquivo original')
        self.recusa(c(self.A, '/etc/passwd'), 'Escolha o arquivo modificado')
        self.recusa(c(self.A, self.A), 'dois arquivos diferentes')
        self.assertEqual((self.lancou, os.path.exists(self.dr + '/runs')), ([], False))
        with patch.object(self.m, '_dr_lanca', lambda *a: pv.fim('O programa não começou: x')):
            self.recusa(c(self.A, self.B), 'não começou')
        self.assertEqual(self.m._dr_comparacoes(), [])
        with open(self.A, 'r+b') as f:                                                               # arquivo pela metade
            f.truncate(os.path.getsize(self.A) // 2)
        try:
            self.compara()
        except SystemExit as e:                                                                      # ended before being seen running: the refusal already says why
            self.assertIn('shorter', e.msg)
        with patch.object(self.m.time, 'time', lambda t=time.time() + 60: t):
            self.assertIn('shorter', self.estado()['falha'])

    def test_uma_por_vez_e_parar(self):
        r = np.random.default_rng(1)
        g = {f'blk.{k}.a.weight': (r.standard_normal((900, 896)), 'F32') for k in range(12)}
        a, b = self.kit.write_gguf(self.pasta + '/ga.gguf', g), self.kit.write_gguf(self.pasta + '/gb.gguf', {n: (x * 1.1 + .1 * r.standard_normal(x.shape), t) for n, (x, t) in g.items()})
        self.arqs += [a, b]
        i, t0 = self.m.diff_repair_r_comparar(None, {'original': a, 'modificado': b})['id'], time.time()
        while time.time() - t0 < 60 and not (self.estado()['rodada'].get('andamento') or {}).get('feitos'):
            time.sleep(.02)
        e = self.estado()
        self.assertEqual((e['viva'], e['rodada']['andamento']['total'], e['rodada']['mapa']), (i, 12, None))
        self.recusa(lambda: self.m.diff_repair_r_comparar(None, {'original': self.A, 'modificado': self.B}), 'Já há uma comparação')
        self.assertEqual(self.m.diff_repair_r_parar(None, {}), {'ok': True})
        self.assertFalse(os.path.exists(os.path.join(self.dr, 'runs', i)))
        self.recusa(lambda: self.m.diff_repair_r_parar(None, {}), 'Nada em andamento')
        self.assertIsNone(self.estado()['rodada'])

    # ---- scan for damage without the original
    def familia(self, nome, n=8, forma=(96, 256), extra=None, semente=5, **mexe):
        """A file with attn_q in n layers; mexe = {'c3': function} damages layer 3."""
        r = np.random.default_rng(semente)
        t = {f'blk.{c}.attn_q.weight': (r.standard_normal(forma), 'F32') for c in range(n)}
        for c, f in mexe.items():
            k = f'blk.{c[1:]}.attn_q.weight'
            t[k] = (f(t[k][0]), 'F32')
        a = self.kit.write_gguf(f'{self.pasta}/{nome}.gguf', dict(t, **(extra or {})))
        self.arqs.append(a)
        return a

    def procura(self, a):
        r = self.m.diff_repair_r_procurar(None, {'modificado': a})
        if not r['guardada']:
            self.obreiro.wait(60)
        return r['id']

    def test_procura_acha_o_tensor_zerado(self):
        extra = {f'blk.{c}.ffn_up_exps.weight': (np.ones((2, 4, 32)), 'F32') for c in range(8)}
        extra.update({'blk.8.attn_q.weight': (np.ones((8, 32)), 'F32'), 'output.weight': (np.ones((8, 32)), 'F32')})
        a = self.familia('zerado', extra=extra, c3=np.zeros_like, c5=lambda x: np.where(x == x[0, 0], np.nan, x))
        antes = bytes(self.s.mem.b)
        i = self.procura(a)
        self.assertEqual(sorted(os.listdir(self.m._dr_runs(i))), ['procura.json', 'report.json', 'worker.log'])
        e = self.estado()
        R = e['rodada']
        A = R['achados']
        self.assertEqual((R['id'], R['busca'], R['situacao'], R['modificado'], R['mapa'], R['carregado'], e['viva']), (i, True, 'pronta', {'nome': 'zerado', 'id': a}, None, None, None))
        self.assertEqual((A['frase'], A['limite'], A['camadas'], [f['nome'] for f in A['familias']]), ('2 tensores suspeitos em 8 examinados.', 6, 9, ['attn_q']))
        L = {l['camada']: l for l in A['familias'][0]['linhas']}
        self.assertEqual([c for c in L if L[c]['suspeito']], [3, 5])
        self.assertGreater(L[3]['nota'], 50)
        self.assertEqual((L[5]['nota'], L[5]['sinal'], L[8]['nao'], L[8]['suspeito']), (None, 'not_finite', 'o tamanho é diferente do resto da família', False))
        self.assertEqual({f['porque']: (f['quantos'], f['tipos']) for f in A['fora']}, {'3 dimensões (especialistas)': (8, ['ffn_up_exps']), 'o tamanho é diferente do resto da família': (1, ['attn_q']),
                                                                                         'fora das camadas: não há irmãos para comparar': (1, ['output.weight'])})
        self.assertEqual((bytes(self.s.mem.b) == antes, pv.DONO), (True, None))
        self.assertEqual(self.m.diff_repair_r_procurar(None, {'modificado': a}), {'ok': True, 'id': i, 'guardada': True})
        os.utime(a, (5, 5))                                                                          # changed: the stored one gets marked, and scanning again runs
        self.assertTrue(self.estado()['rodada']['velha'])
        self.assertNotEqual(self.procura(a), i)

    def test_procura_num_arquivo_sao_ou_sem_familia(self):
        self.procura(self.familia('sao'))
        self.assertEqual(self.estado()['rodada']['achados']['frase'], 'Nenhum tensor suspeito em 8 examinados.')
        self.assertEqual(self.m._dr_porque_fora({'why': 'only 4 usable layers; 5 are needed', 'dims': [2, 2]}), 'a família tem só 4 camadas que dá para comparar, e são precisas 5')
        self.procura(self.A)                                                                         # only 4 layers per family: nothing to say, which is not "no suspects"
        A = self.estado()['rodada']['achados']
        self.assertEqual((A['frase'], A['familias'], sum(f['quantos'] for f in A['fora'])), ('Nenhum tensor pôde ser examinado neste arquivo.', [], 10))

    def test_procura_familia_com_dois_tipos(self):
        r = np.random.default_rng(6)
        x = lambda c: r.standard_normal((96, 256)) * (c != 3)
        t = {f'blk.{c}.ffn_down.weight': (x(c), 'F16' if c % 2 else 'Q8_0') for c in range(12)}
        t.update({f'blk.{c}.attn_q.weight': (x(9), 'F16' if c < 2 else 'Q8_0') for c in range(12)})
        t['blk.12.ffn_down.weight'] = (x(9), 'F32')
        a = self.kit.write_gguf(self.pasta + '/misto.gguf', t)
        self.arqs.append(a)
        self.procura(a)
        A = self.estado()['rodada']['achados']
        L = {f['nome']: {l['camada']: l for l in f['linhas']} for f in A['familias']}
        self.assertEqual({n: sorted(ls) for n, ls in L.items()}, {'ffn_down · F16': [1, 3, 5, 7, 9, 11], 'ffn_down · Q8_0': [0, 2, 4, 6, 8, 10], 'attn_q': list(range(12))})
        self.assertEqual((list(L)[0], [c for c, l in L['ffn_down · F16'].items() if l['suspeito']]), ('ffn_down · F16', [3]))
        dois = 'só 2 camadas com o tipo F16 na família, e são precisas 5'
        self.assertEqual([c for c, l in L['attn_q'].items() if l['nao'] == dois], [0, 1])
        self.assertEqual({f['porque']: (f['quantos'], f['tipos']) for f in A['fora']}, {dois: (2, ['attn_q']), 'só 1 camada com o tipo F32 na família, e são precisas 5': (1, ['ffn_down'])})

    def test_procura_modelo_dividido(self):
        r = np.random.default_rng(3)
        t = {f'blk.{c}.attn_q.weight': (r.standard_normal((64, 64)) * (c != 4), 'F32') for c in range(8)}
        ps = [self.kit.write_gguf(f'{self.pasta}/p-0000{k + 1}-of-00002.gguf', dict(list(t.items())[k::2]), {'split.count': 2}) for k in range(2)]
        self.arqs.append(ps[0])
        self.procura(ps[0])
        self.assertEqual(self.estado()['rodada']['achados']['frase'], '1 tensor suspeito em 8 examinados.')

    def test_recusas_ao_procurar(self):
        p = lambda a: lambda: self.m.diff_repair_r_procurar(None, {'modificado': a} if a else {})
        self.recusa(p(None), 'Escolha o arquivo modificado')
        self.recusa(p('/etc/passwd'), 'Escolha o arquivo modificado')
        self.m.DR_JOB['rodando'] = True
        self.recusa(p(self.A), 'Espere terminar')
        self.m.DR_JOB['rodando'] = False
        self.assertEqual((self.lancou, os.path.exists(self.dr + '/runs')), ([], False))
        with patch.object(self.m, '_dr_lanca', lambda *a: pv.fim('O programa não começou: x')):
            self.recusa(p(self.A), 'não começou')
        self.assertEqual(self.m._dr_comparacoes(), [])
        a = self.familia('metade')
        with open(a, 'r+b') as f:
            f.truncate(os.path.getsize(a) // 2)
        try:
            self.procura(a)
        except SystemExit as e:
            self.assertIn('shorter', e.msg)
        with patch.object(self.m.time, 'time', lambda t=time.time() + 60: t):
            e = self.estado()
        self.assertIn('shorter', e['falha'])
        self.assertTrue(e['falha_busca'])

    def test_procura_e_comparacao_uma_por_vez_e_parar(self):
        a = self.familia('grande', 24, (900, 896))
        i = self.m.diff_repair_r_procurar(None, {'modificado': a})['id']
        e = self.estado()
        self.assertEqual((e['viva'], e['rodada']['busca'], e['rodada']['achados']), (i, True, None))
        self.recusa(lambda: self.m.diff_repair_r_comparar(None, {'original': self.A, 'modificado': self.B}), 'Já há uma procura')
        self.recusa(lambda: self.m.diff_repair_r_procurar(None, {'modificado': self.A}), 'Já há uma procura')
        self.assertEqual(self.m.diff_repair_r_parar(None, {}), {'ok': True})
        self.assertIsNotNone(self.obreiro.poll())
        self.assertEqual((os.path.exists(self.m._dr_runs(i)), self.estado()['rodada']), (False, None))
        g = self.kit.write_gguf(self.pasta + '/g2.gguf', {f'blk.{k}.a.weight': (np.random.default_rng(k).standard_normal((900, 896)), 'F32') for k in range(12)})
        self.arqs.append(g)
        self.m.diff_repair_r_comparar(None, {'original': a, 'modificado': g})
        self.recusa(lambda: self.m.diff_repair_r_procurar(None, {'modificado': self.A}), 'Já há uma comparação')
        self.m.diff_repair_r_parar(None, {})

    def test_andamento_da_procura(self):
        d = self.pasta + '/reg'
        os.makedirs(d)
        with open(d + '/worker.log', 'w') as f:
            f.write('0 of 90 tensors examined (0.0% of the bytes)\n40 of 90 tensors examined (31.5% of the bytes)\n')
        self.assertEqual(self.m._dr_andamento(d), {'feitos': 40, 'total': 90, 'pct': 31.5, 'erro': ''})

    def test_procura_nao_copia_nao_mede_nao_guarda(self):
        c = self.compara()
        os.rename(self.m._dr_runs(c), self.m._dr_runs('2026-01-01-000000'))
        self.faz('copiar', {'id': '2026-01-01-000000', 'camada': 2})
        i = self.procura(self.B)                                                                     # o proprio arquivo carregado
        for rota, q in (('copiar', {'tudo': 1}), ('medir', {'bateria': 'b'}), ('salvar', {}), ('salvar', {'aproveita': 1})):
            self.recusa(lambda: getattr(self.m, 'diff_repair_r_' + rota)(None, dict(q, id=i)), 'olhou um arquivo só')
        e = self.estado(id=i)
        self.assertEqual((e['rodada']['id'], 'copiados' in e['rodada'], 'medidas' in e['rodada'], e['nossos']), (i, False, False, 1))
        self.assertEqual({r['id']: (r['busca'], r['original']) for r in e['comparacoes']}, {i: (True, None), '2026-01-01-000000': (False, 'bom')})
        self.assertEqual(self.estado()['rodada']['id'], '2026-01-01-000000')                         # with no request, the comparison the copied tensors came from
        self.faz('desfazer')                                                                         # and undo still works
        self.assertTrue(self.s.igual())
        self.assertEqual(self.estado()['rodada']['id'], i)

    @unittest.skipUnless(os.path.isdir('/proc/self'), 'precisa de /proc')
    def test_worker_sh_de_verdade(self):
        def lanca(pasta, a, b=None):
            with open(pasta + '/worker.sh', 'w') as f:
                f.write(self.m._dr_comando(pasta, a, b))
            self.obreiro = subprocess.Popen(['/bin/sh', pasta + '/worker.sh'])
            threading.Thread(target=self.obreiro.wait, daemon=True).start()
        with patch.object(self.m, '_dr_lanca', lanca), patch.object(self.m, '_dm_vivo', self.vivo_de_verdade):
            i, t0 = self.m.diff_repair_r_comparar(None, {'original': self.A, 'modificado': self.B})['id'], time.time()
            while self.m._dm_vivo(self.m._dr_runs(i)) and time.time() - t0 < 60:
                time.sleep(.02)
            self.assertEqual((self.estado()['rodada']['situacao'], self.m._dr_andamento(self.m._dr_runs(i))['feitos']), ('pronta', 10))
            i, t0 = self.m.diff_repair_r_procurar(None, {'modificado': self.familia('zerado', c3=np.zeros_like)})['id'], time.time()
            while self.m._dm_vivo(self.m._dr_runs(i)) and time.time() - t0 < 60:
                time.sleep(.02)
            self.assertEqual(self.estado(id=i)['rodada']['achados']['frase'], '1 tensor suspeito em 8 examinados.')

    def test_servico_com_a_vez_mais_baixa(self):
        d = self.pasta + '/l'
        os.makedirs(d)
        with patch.object(self.m.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stderr='')) as run:
            self.lanca_de_verdade(d, 'a b.gguf', '$(x).gguf')
        c = run.call_args[0][0]
        self.assertEqual((c[0], '--unit=live-weights-compare-repair' in c, 'Nice=15' in c, c[-2:]), ('systemd-run', True, True, ['/bin/sh', os.path.join(d, 'worker.sh')]))
        t = open(d + '/worker.sh', encoding='utf-8').read()
        self.assertIn("'a b.gguf' '$(x).gguf' --out", t)
        for x in ('OMP', 'OPENBLAS', 'MKL'):
            self.assertIn(f'--setenv={x}_NUM_THREADS=4', c)
        with patch.object(self.m.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stderr='')) as run:
            self.lanca_de_verdade(d, 'm-00001-of-00002.gguf')                                        # the scan: the same service, with all the parts
        self.assertEqual(run.call_args[0][0], c)
        t = open(d + '/worker.sh', encoding='utf-8').read()
        self.assertIn('repair_equation.py', t)
        self.assertIn('m-00001-of-00002.gguf m-00002-of-00002.gguf --scan --out', t)
        with patch.object(self.m.subprocess, 'run', return_value=SimpleNamespace(returncode=1, stderr='nao deu')):
            self.recusa(lambda: self.lanca_de_verdade(d, 'a', 'b'), 'nao deu')

    # ---- copiar
    def test_copia_um_a_camada_tudo_e_desfaz(self):
        i, n = self.compara(), self.AT.format(1)
        self.faz('copiar', {'id': i, 'tensor': n})
        self.assertEqual((self.mem(n), list(self.s.est['editados']), list(self.s.est['posse'][n])), (self.do_arquivo(self.A, n), [n], ['Reparo']))
        l = self.linhas()[n]
        self.assertRegex(l['copiado'], r'^\d\d:\d\d$')
        self.recusa(lambda: self.m.diff_repair_r_copiar(None, {'id': i, 'tensor': n}), 'já foi copiado')
        self.faz('copiar', {'id': i, 'camada': 1})
        self.assertEqual(set(self.s.est['editados']), {n, self.SS.format(1)})
        self.faz('copiar', {'id': i, 'tudo': 1})
        self.assertEqual(set(self.s.est['editados']), self.COPIAVEIS)
        for n in self.s.tensores:                                                                    # the copied ones are the original; the rest was not even touched
            self.assertEqual(self.mem(n), self.do_arquivo(self.A if n in self.COPIAVEIS else self.B, n), n)
        e = self.estado()
        self.assertEqual((e['nossos'], e['rodada']['copiados'], e['rodada']['faltam'], e['job']['tipo']), (5, 5, 0, 'copiar'))
        self.recusa(lambda: self.m.diff_repair_r_copiar(None, {'id': i, 'tudo': 1}), 'Não sobrou')
        self.faz('desfazer', {'tensor': 'output.weight'})
        self.assertEqual((self.mem('output.weight'), len(self.s.est['editados'])), (self.do_arquivo(self.B, 'output.weight'), 4))
        self.faz('desfazer')
        self.assertTrue(self.s.igual())
        self.assertEqual((self.s.est['editados'], self.s.est['posse'], self.s.est['diff_repair'], self.estado()['nossos']), ({}, {}, {}, 0))
        self.recusa(lambda: self.m.diff_repair_r_desfazer(None, {}), 'nada copiado')

    def test_com_o_original_carregado_poe_o_dano(self):
        self.carrega(self.A)
        i, n = self.compara(), self.SS.format(1)
        self.faz('copiar', {'id': i, 'tensor': n})
        self.assertEqual((self.mem(n), 'copiado do modificado' in self.s.est['editados'][n][0]), (self.do_arquivo(self.B, n), True))
        self.faz('salvar', {'id': i})
        self.assertRegex(self.estado()['rodada']['salva']['nome'], r'^dano-bom-\d{8}-\d{6}$')

    def test_recusas_ao_copiar(self):
        i = self.compara()
        c = lambda **q: lambda: self.m.diff_repair_r_copiar(None, dict({'id': i}, **q))
        self.recusa(c(tensor=self.SS.format(2)), 'está em “não tocar”')
        self.recusa(c(tensor=self.SS.format(3)), 'o tipo é diferente')
        self.recusa(c(tensor=self.AT.format(3)), 'não difere')
        self.recusa(c(), 'Diga o que copiar')
        self.recusa(c(camada=3), 'Não sobrou')
        self.recusa(c(id='nao-ha', tudo=1), 'não está guardada')
        n = self.AT.format(0)
        end = self.s.ende.pop(n)
        self.recusa(c(tensor=n), 'não alcança')
        self.s.ende[n] = end
        with patch.object(srv, 'EFEITO', {'attn_output.weight': False}):
            self.recusa(c(tensor=n), 'o motor não usa')
        pv.pegar('Outra aba', 'medindo')
        self.recusa(c(tudo=1), 'Outra aba')
        self.assertIn('Outra aba', self.estado()['ocupado'])
        pv.DONO = None
        pv.tomar(self.s, 'Editor', n)
        self.s.marcar(n, 'celula')
        self.recusa(c(tensor=n), 'editado por Editor')
        self.s.est.update(editados={}, posse={})
        self.assertTrue(self.s.igual())
        os.utime(self.A, (5, 5))
        self.recusa(c(tudo=1), 'Compare de novo')
        self.assertTrue(self.estado()['rodada']['velha'])

    def test_desfazer_vale_com_a_comparacao_velha(self):
        self.faz('copiar', {'id': self.compara(), 'tudo': 1})
        os.utime(self.A, (5, 5))
        self.assertEqual(self.estado()['nossos'], 5)
        self.faz('desfazer')
        self.assertTrue(self.s.igual())

    def test_so_desfaz_o_que_e_seu(self):
        n = self.AT.format(3)
        pv.tomar(self.s, 'Editor', n)
        self.s.mem.gravar(self.s.ende[n], b'\1\2\3\4')
        self.s.marcar(n, 'celula')
        self.faz('copiar', {'id': self.compara(), 'camada': 2})
        self.faz('desfazer')
        self.assertEqual((list(self.s.est['editados']), self.mem(n)[:4]), ([n], b'\1\2\3\4'))

    def test_restaurar_no_editor_conta_aqui(self):
        i = self.compara()
        self.faz('copiar', {'id': i, 'tudo': 1})
        srv.a_restaurar(self.s, {'t': 'tudo'})
        e = self.estado()
        self.assertEqual((self.s.igual(), e['nossos'], e['rodada']['copiados'], e['rodada']['faltam']), (True, 0, 0, 5))

    def test_parar_no_meio_da_copia(self):
        i, real, feitos = self.compara(), self.m._dr_poe, []

        def poe(s, n, *a):
            real(s, n, *a)
            feitos.append(n)
            if len(feitos) == 2:
                self.m.diff_repair_r_parar(None, {})
        with patch.object(self.m, '_dr_poe', poe):
            self.faz('copiar', {'id': i, 'tudo': 1})
        self.assertEqual((set(self.s.est['editados']), len(feitos), self.m.DR_JOB['aviso']), (set(feitos), 2, 'Parado. O que já foi copiado continua copiado.'))
        for n in self.COPIAVEIS:
            self.assertEqual(self.mem(n), self.do_arquivo(self.A if n in feitos else self.B, n))
        self.assertEqual(sorted(feitos), feitos)                                                     # from the first layer to the last
        self.faz('desfazer')
        self.assertTrue(self.s.igual())

    def test_escrita_que_nao_pega_devolve_o_tensor(self):
        i, n, real = self.compara(), self.AT.format(2), self.s.mem.gravar
        vez = []

        def gravar(end, dados):
            vez.append(1)
            real(end, bytes(dados)[:-4] + b'\0\0\0\0' if len(vez) == 1 else dados)
        with patch.object(self.s.mem, 'gravar', gravar):
            self.faz('copiar', {'id': i, 'tensor': n}, erro='não ficou igual')
        self.assertTrue(self.s.igual() and not self.s.est['editados'] and not self.s.est.get('diff_repair'))
        with patch.object(self.s.mem, 'gravar', lambda *a: pv.fim('Este llama.cpp usa o arquivo')):  # nem comeca a escrever: a marca sai
            self.faz('copiar', {'id': i, 'tensor': n}, erro='Este llama.cpp')
        self.assertEqual(self.s.est['editados'], {})
        self.s.mem.b[self.s.ende[n] + 9000] ^= 1                                                     # memory that already differed from the file, in a spot the pv.confere samples do not look at
        self.faz('copiar', {'id': i, 'tensor': n}, erro='não confere')

    # ---- what the 26/12 review found
    def test_copia_pela_metade_nao_parece_inteira(self):
        """Copied, restored in the Weight editor, copied again and the panel died midway: the record of the first copy does not count for the second."""
        i, n, real, foto = self.compara(), self.AT.format(2), self.s.mem.gravar, {}
        self.faz('copiar', {'id': i, 'tensor': n})
        srv.a_restaurar(self.s, {'t': 'tudo'})

        def gravar(end, d):
            if not foto:
                real(end, bytes(d)[:len(d) // 2])
                foto.update(est=self.le(self.s.arq_estado), mem=bytes(self.s.mem.b))                 # what is left on disk and in memory
            real(end, d)
        with patch.object(self.s.mem, 'gravar', gravar):
            self.faz('copiar', {'id': i, 'tensor': n})
        self.s.est, self.s.mem.b[:] = foto['est'], foto['mem']
        l = self.linhas()[n]
        self.assertEqual((l['copiado'], 'parou no meio' in l['nao'], self.estado()['nossos']), ('', True, 1))
        self.faz('desfazer')
        self.assertTrue(self.s.igual())

    def test_arquivo_carregado_trocado_depois_da_carga(self):
        i, n = self.compara(), self.AT.format(1)
        self.faz('copiar', {'id': i, 'tensor': n})
        shutil.copy(self.B, self.B + '.n')
        import gc
        gc.collect()
        os.replace(self.B + '.n', self.B)
        os.utime(self.B)                                                                             # on Linux ctime would be enough; on Windows it is the creation date
        e, antes = self.estado(), bytes(self.s.mem.b)
        self.assertEqual((e['trocado'], [m['nome'] for m in e['modelos'] if m['carregado']], e['nossos']), (True, [], 1))
        self.recusa(lambda: self.m.diff_repair_r_desfazer(None, {}), 'não há de onde devolver')      # restoring would put in the bytes of the new file
        j = self.compara()
        self.assertIsNone(self.estado(id=j)['rodada']['carregado'])
        for rota, q in (('copiar', {'tudo': 1}), ('salvar', {}), ('medir', {'bateria': 'b'})):
            self.recusa(lambda: getattr(self.m, 'diff_repair_r_' + rota)(None, dict(q, id=j)), 'mudou no disco depois da carga')
        self.assertEqual(bytes(self.s.mem.b), antes)

    @unittest.skipUnless(os.path.isdir('/proc/self'), 'precisa de /proc')
    def test_hora_em_que_o_motor_comecou(self):
        t = self.ligado_de_verdade(SimpleNamespace(pid=os.getpid()))                                  # these tests started seconds ago, never in the future beyond the tolerance
        self.assertTrue(time.time() - 3600 < t < time.time() + 4, t - time.time())

    def test_recusado_fica_de_fora_e_o_resto_segue(self):
        i, n = self.compara(), self.AT.format(0)
        self.s.mem.b[self.s.ende[n] + 9000] ^= 1                                                     # outside the pv.confere samples
        self.faz('copiar', {'id': i, 'tudo': 1})
        J = self.estado()['job']
        self.assertEqual((set(self.s.est['editados']), J['aviso'], [x['nome'] for x in J['pulados']]), (self.COPIAVEIS - {n}, '4 de 5 tensores copiados. Os outros ficaram de fora.', [n]))
        self.assertIn('não confere', J['pulados'][0]['porque'])
        for x in self.COPIAVEIS - {n}:
            self.assertEqual(self.mem(x), self.do_arquivo(self.A, x))
        self.faz('desfazer')
        self.assertEqual(self.estado()['job']['pulados'], [])

    def test_motor_que_sai_no_meio_nao_escreve_mais(self):
        i, vez, real = self.compara(), [], self.s.mem.gravar

        def gravar(end, d):
            vez.append(end)
            real(end, d)
            self.saiu = True
        self.saiu = False
        with patch.object(self.s.mem, 'gravar', gravar), patch.object(self.m, '_dr_pedacos', lambda t, passo=0: [(0, 64), (64, t['bytes'] - 64)]), patch.object(pv, 'nascimento', lambda pid: None if self.saiu else '1'):
            self.faz('copiar', {'id': i, 'tudo': 1}, erro='saiu do ar durante a cópia')
        self.assertEqual((len(vez), len(self.s.est['editados'])), (1, 1))                            # nem o segundo pedaco, nem a devolucao, nem o proximo tensor

    def test_mesmo_nome_em_pastas_diferentes_nao_guarda_edicao(self):
        for d, a in (('bom', self.A), ('ruim', self.B)):
            os.makedirs(f'{self.pasta}/{d}')
            shutil.copy(a, f'{self.pasta}/{d}/modelo.gguf')
        self.arqs = [f'{self.pasta}/{d}/modelo.gguf' for d in ('bom', 'ruim')]
        self.carrega(self.arqs[1])
        i = self.compara(*self.arqs)
        self.assertEqual([m['nome'] for m in self.estado()['modelos']], ['bom/modelo', 'ruim/modelo'])
        self.recusa(lambda: self.m.diff_repair_r_salvar(None, {'id': i}), 'têm o mesmo nome')
        self.faz('copiar', {'id': i, 'tudo': 1})                                                     # copying does not depend on the name
        self.assertEqual(len(self.s.est['editados']), 5)

    def test_medida_conta_as_outras_edicoes(self):
        i, n = self.compara(), self.AT.format(3)
        self.regra = {'p1': bool, 'p2': bool}
        self.faz('medir', {'id': i, 'bateria': 'b'})
        pv.tomar(self.s, 'Editor', n)
        self.s.marcar(n, 'celula')
        self.s.mem.gravar(self.s.ende[n], b'\1\2\3\4')
        self.assertFalse(self.estado()['rodada']['medidas']['atual'])
        self.faz('medir', {'id': i, 'bateria': 'b'})
        M = self.estado()['rodada']['medidas']
        self.assertEqual((M['atual'], M['primeira'] == M['ultima'], [x['outras'] for x in M['lista']]), (True, True, [0, 1]))      # without the edit and with it are not comparable
        srv.a_restaurar(self.s, {'t': 'tudo'})
        self.assertFalse(self.estado()['rodada']['medidas']['atual'])

    def test_diferenca_fora_dos_pesos(self):
        c = self.kit.write_gguf(self.pasta + '/modelo-c.gguf', self.tensores(), {'tokenizer.chat_template': 'x', 'tokenizer.ggml.model': 'y', 'general.name': 'z', 'toy.block_count': 9})
        self.arqs.append(c)
        self.compara(self.A, c)
        M = self.estado()['rodada']['mapa']
        self.assertEqual((M['frase'], M['baixo']), ('Os dois arquivos têm os mesmos pesos.', ['Os arquivos também diferem fora dos pesos: chat template, tokenizer, descrição do arquivo, configuração do modelo. Isso não se repara copiando tensores.']))
        self.assertEqual(self.m._dr_fora_dos_pesos({'metadata': []}), '')

    def test_estado_ve_o_modelo_recarregado(self):
        i = self.compara()
        self.faz('copiar', {'id': i, 'tudo': 1})
        velha, nova = self.s, copy.copy(self.s)
        nova.pid, nova.inicio, nova.est = 2, '2', {'inicio': '2', 'modelo': self.s.modelo, 'editados': {}, 'posse': {}, 'ende': self.s.ende}

        def sessao():
            srv.SES['s'] = nova
            return nova
        with patch.object(srv, 'sessao', sessao):
            e = self.estado()
        self.assertEqual((e['nossos'], e['rodada']['copiados'], e['rodada']['carregado']), (0, 0, 'modificado'))
        srv.SES['s'] = velha
        with srv.TRAVA, patch.object(pv, 'nascimento', lambda pid: None):                            # lock busy and the engine is already another one: does not show the old count
            self.assertEqual(self.estado()['nossos'], 0)

    def test_comecar_logo_depois_de_parar(self):
        d, ja = self.pasta + '/l', SimpleNamespace(returncode=1, stderr='Unit live-weights-compare-repair.service was already loaded or has a fragment file.')
        os.makedirs(d)
        with patch.object(self.m.time, 'sleep'), patch.object(self.m.subprocess, 'run', side_effect=[ja, SimpleNamespace(returncode=0, stderr='')]) as run:
            self.lanca_de_verdade(d, 'a', 'b')
        self.assertEqual(run.call_count, 2)
        with patch.object(self.m.time, 'sleep'), patch.object(self.m.subprocess, 'run', return_value=ja):
            self.recusa(lambda: self.lanca_de_verdade(d, 'a', 'b'), 'de novo em instantes')

    def le_texto(self, arq):
        with open(arq, encoding='utf-8', newline='') as f:
            return f.read()

    def test_carga_nova_nada_copiado(self):
        i = self.compara()
        self.faz('copiar', {'id': i, 'tudo': 1})
        self.regra = {'p1': bool, 'p2': bool}
        self.faz('medir', {'id': i, 'bateria': 'b'})
        self.assertTrue(self.estado()['rodada']['medidas'])
        self.carrega(self.B, pid=2)
        r = self.estado()['rodada']
        self.assertEqual((r['copiados'], r['faltam'], r['medidas']), (0, 5, None))
        real = self.m._dr_poe

        def recarrega(s, *a):
            real(s, *a)
            self.carrega(self.B, pid=3)
        with patch.object(self.m, '_dr_poe', recarrega):
            self.faz('copiar', {'id': i, 'tudo': 1}, erro='recarregou no meio')
        self.assertTrue(self.s.igual())

    def test_outra_comparacao_do_mesmo_modelo(self):
        t = self.tensores()
        t[self.AT.format(1)] = (t[self.AT.format(1)][0] * 2, 'F32')
        c = self.kit.write_gguf(self.pasta + '/outro.gguf', t)
        self.arqs.append(c)
        a, n = self.compara(), self.AT.format(1)
        self.faz('copiar', {'id': a, 'tensor': n})
        os.rename(self.m._dr_runs(a), self.m._dr_runs('2026-01-01-000000'))                          # the names are per second
        b = self.compara(c, self.B)
        self.assertIn('outro arquivo', self.linhas(id=b)[n]['nao'])
        self.recusa(lambda: self.m.diff_repair_r_copiar(None, {'id': b, 'tensor': n}), 'outro arquivo')
        self.assertTrue(self.linhas(id='2026-01-01-000000')[n]['copiado'])

    def test_enchimento_nao_vai_para_a_memoria(self):
        t = {'tipo': 'Q4_K', 'dims': [256, 1], 'n': 256, 'bytes': 160}
        self.assertEqual((self.m._dr_uteis(t), self.m._dr_pedacos(t, 100)), (144, [(0, 100), (100, 44)]))
        self.m._dr_cabe('x', t, dict(t, bytes=144))
        self.recusa(lambda: self.m._dr_cabe('x', t, dict(t, dims=[1, 256])), 'tamanho')

    # ---- medir
    def test_medidas(self):
        i, n = self.compara(), self.AT.format(2)
        self.regra = {'p1': lambda ed: n in ed, 'p2': lambda ed: 'Zinco!'}
        self.recusa(lambda: self.m.diff_repair_r_medir(None, {'id': i, 'bateria': 'nao'}), 'não está guardada')
        self.faz('medir', {'id': i, 'bateria': 'b'})
        M = self.estado()['rodada']['medidas']
        self.assertEqual((M['primeira']['certas'], M['ultima']['de'], M['atual'], len(M['lista']), M['primeira']['copiados']), (1, 2, True, 1, 0))
        self.faz('copiar', {'id': i, 'tensor': n})
        self.assertFalse(self.estado()['rodada']['medidas']['atual'])                                # copied after measuring: the measurement is from before
        self.faz('medir', {'id': i, 'bateria': 'b'})
        M = self.estado()['rodada']['medidas']
        self.assertEqual((M['primeira']['certas'], M['ultima']['certas'], M['atual'], len(M['lista'])), (1, 2, True, 2))
        g = self.le(self.m._dr_runs(i) + '/medidas.json')[-1]
        self.assertEqual((g['copiados'], g['outras_edicoes'], [x['certo'] for x in g['respostas']]), ([n], [], [True, True]))
        self.regra['p1'] = lambda ed: self.m.DR_PARA.set() or 'x'
        self.faz('medir', {'id': i, 'bateria': 'b'})
        self.assertEqual((len(self.estado()['rodada']['medidas']['lista']), self.m.DR_JOB['aviso'][:7]), (2, 'Parado.'))

        def recusou(*a):
            raise self.m.urllib.error.HTTPError('u', 500, 'x', {}, None)
        def uma(txt, n):
            return recusou() if txt == 'p1' else ('ouro', [])
        with patch.object(tabs.measurements, 'pedir', uma):
            self.faz('medir', {'id': i, 'bateria': 'b'})                                             # the engine refused one question: wrong, and the measurement goes on
        self.assertEqual(self.estado()['rodada']['medidas']['ultima']['certas'], 1)
        with patch.object(tabs.measurements, 'pedir', recusou):
            self.faz('medir', {'id': i, 'bateria': 'b'}, erro='recusou as perguntas (erro 500)')     # refused all of them: that is not a measurement
        for c in (404, 503):                                                                         # no model running: stops at the first one

            def fora(txt, n):
                if txt == 'p2':
                    raise self.m.urllib.error.HTTPError('u', c, 'x', {}, None)
                return 'ouro', []
            with patch.object(tabs.measurements, 'pedir', fora):
                self.faz('medir', {'id': i, 'bateria': 'b'}, erro=f'(erro {c})')
        with patch.object(tabs.measurements, 'pedir', side_effect=OSError('o motor caiu')):
            self.faz('medir', {'id': i, 'bateria': 'b'}, erro='o motor caiu')
        self.assertEqual(len(self.estado()['rodada']['medidas']['lista']), 3)

    # ---- guardar
    def test_edicao_guardada_volta_pelo_carregador_do_painel(self):
        i, n = self.compara(), self.SS.format(1)
        self.faz('copiar', {'id': i, 'tensor': n})
        self.faz('salvar', {'id': i})
        a = self.estado()['rodada']['salva']
        self.assertRegex(a['nome'], r'^reparo-ruim-\d{8}-\d{6}$')
        self.assertEqual((a['tensores'], os.listdir(srv.EDICOES)), (1, [a['nome'] + '.pvz']))
        self.assertIn('só há um', self.recusa(lambda: self.m.diff_repair_r_salvar(None, {'id': i, 'aproveita': 1})))
        self.faz('desfazer')
        os.rename(srv._arq_edicao(a['nome']), srv._arq_edicao('um'))
        self.poe(self.m._dr_runs(i) + '/edicoes.json', [])
        antes = bytes(self.s.mem.b)
        self.faz('salvar', {'id': i, 'aproveita': 1})                                                # nothing copied: everything that can be copied goes
        b = self.estado()['rodada']['salva']
        self.assertEqual((b['tensores'], bytes(self.s.mem.b) == antes, self.m.diff_repair_r_salvar(None, {'id': i, 'aproveita': 1})), (5, True, {'ok': True, 'nome': b['nome']}))
        e = [x for x in self.m._mt_edicoes(self.s) if x['id'] == 'salva:' + b['nome']]               # the Tensors behind the effect tab sees it
        self.assertEqual(set(e[0]['pecas']), self.COPIAVEIS)
        srv.a_carregar(self.s, {'nome': b['nome']})
        for n in self.s.tensores:
            self.assertEqual(self.mem(n), self.do_arquivo(self.A if n in self.COPIAVEIS else self.B, n), n)
        self.assertIn('editado por Editor', self.linhas()[self.AT.format(0)]['nao'])
        srv.a_restaurar(self.s, {'t': 'tudo'})
        self.assertTrue(self.s.igual())

    def test_guardar_parado_nao_deixa_resto(self):
        i, real = self.compara(), self.m._dr_cabe
        with patch.object(self.m, '_dr_cabe', lambda *a: (real(*a), self.m.DR_PARA.set())):
            self.faz('salvar', {'id': i})
        self.assertEqual((os.listdir(srv.EDICOES), self.m.DR_JOB['aviso'], self.estado()['rodada']['salva']), ([], 'Parado. Nada foi guardado.', None))

    def test_nome_cabe_no_limite_do_painel(self):
        longo = self.pasta + '/' + 'Modelo-Muito_Comprido.v2-' * 4 + 'Q8_0.gguf'
        shutil.copy(self.B, longo)
        self.arqs[1] = longo
        self.carrega(longo)
        self.faz('salvar', {'id': self.compara(self.A, longo)})
        self.assertRegex(self.estado()['rodada']['salva']['nome'], r'-\d{8}-\d{6}$')

    # ---- rotas
    def test_o_que_deixa_edicao_e_so_do_dono(self):
        so, sem = set(), set()
        self.m.diff_repair_ligar(SimpleNamespace(SEM_TRAVA=sem, SO_DONO=so))
        self.assertEqual((so, sem), ({'diff_repair_copiar', 'diff_repair_desfazer', 'diff_repair_salvar'}, set(self.m.diff_repair_rotas())))
        self.assertIn('Desfazer', pv.COMO['Reparo'])
        with patch.object(sandbox, 'LOCAIS', {'127.0.0.1'}), patch.object(sandbox, '_chave', lambda: 'k'), patch.object(srv, 'SO_DONO', so):
            self.assertIn('owner-only', sandbox.autoriza('diff_repair_copiar', {}, '127.0.0.1', {}))
            self.assertIsNone(sandbox.autoriza('diff_repair_copiar', {}, '127.0.0.1', {'X-Pesos-Dono': 'k'}))
            self.assertIsNone(sandbox.autoriza('diff_repair_estado', {}, '127.0.0.1', {}))

    def test_estado_nao_espera_a_trava(self):
        self.compara()
        with srv.TRAVA:
            self.assertEqual(self.estado()['rodada']['situacao'], 'pronta')

    def test_um_trabalho_por_vez(self):
        i = self.compara()
        self.m.DR_JOB['rodando'] = True
        self.recusa(lambda: self.m.diff_repair_r_salvar(None, {'id': i}), 'Espere terminar')
        self.m.DR_JOB['rodando'] = False


for _n in [n for n in dir(Metodos) if n.startswith('test_')]:        # those of the parent class already run there
    setattr(CompararReparar, _n, None)


class FichasDasPecas(Metodos):
    """The Part cards tab with toy GGUFs: header, model split into parts, and the gates that block a measurement from another model."""

    def setUp(self):
        super().setUp()
        import measurements
        self.papeis, self.nomes = measurements.PAPEIS, self.pasta + '/nomes_t'
        os.makedirs(self.nomes)
        self.dois = [self.gguf(f'Qwen-Q8-0000{k}-of-00002.gguf', ts) for k, ts in ((1, ['token_embd.weight', 'blk.0.attn_q.weight']), (2, ['blk.1.attn_q.weight', 'blk.1.coisa_nova.weight']))]
        self.outro = self.gguf('phi-Q4.gguf', ['blk.0.attn_q.weight'], 'llama')
        lista = [{'id': a, 'nome': n, 'gb': 0, 'tam': os.path.getsize(a)} for a, n in ((self.dois[0], 'Qwen-Q8'), (self.outro, 'phi-Q4'))]
        for alvo, k, v in ((self.m, 'part_cards_SRV', srv), (self.m, 'diff_repair_SRV', srv), (self.m, '_modelos', lambda: lista), (self.m, '_dr_sessao', lambda: None), (tabs, 'tensor_names_PASTA', self.nomes), (tabs, 'tensor_names_ARQ', self.nomes + '/nomes.json')):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.m._PC_LIDOS.clear()
        self.medir()

    def gguf(self, nome, tensores, arq='qwen4exp'):
        t = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
        kv = [('general.architecture', struct.pack('<I', 8) + t(arq)), ('tokenizer.ggml.tokens', struct.pack('<IIQ', 9, 8, 3) + t('a') + t('bé') + t('')), ('tokenizer.ggml.scores', struct.pack('<IIQ', 9, 6, 2) + bytes(8))]
        kv += [(f'{arq}.{k}', struct.pack('<II', 4, v)) for k, v in (('block_count', 2), ('ssm.state_size', 128), ('ssm.group_count', 16), ('ssm.time_step_rank', 32), ('hyper_connection.low_rank', 256), ('hyper_connection.count', 4))]
        b = b'GGUF' + struct.pack('<IQQ', 3, len(tensores), len(kv)) + b''.join(t(k) + v for k, v in kv)
        b += b''.join(t(n) + struct.pack('<IQQIQ', 2, 32, 4, 8, 0) for n in tensores)
        with open(os.path.join(self.pasta, nome), 'wb') as f:
            f.write(b + bytes(64))
        return os.path.join(self.pasta, nome)

    def medir(self, modelo='Qwen-Q8', arqs=None):
        tot = {'n': 10, 'original': 8, 'atual': 3, 'perdas': 6, 'ganhos': 1, 'p': .1}
        p = {'attn_q.weight': {'efeito': 'Colapso', 'certeza': 'alta', 'quando': '25/12 02:10', 'teste': {'A': {'total': tot}, 'C': {'assunto': 'tabela'}}}, 'token_embd.weight': {'efeito': 'Teste incompleto', 'certeza': 'baixa', 'quando': '25/12', 'teste': {'A': {'erro': 'caiu'}}},
             'coisa_nova.weight': {'efeito': 'Sem teste neste modelo', 'certeza': 'baixa', 'quando': '', 'teste': {}}}
        plano = {'attn_q.weight': {'alvos': ['blk.1.attn_q.weight']}, 'token_embd.weight': {'alvos': ['token_embd.weight']}, 'coisa_nova.weight': {'alvos': []}}
        for a, x in (('nomes.json', {'nomes': p}), ('regras.json', {'identidade': [[a, os.stat(a).st_size, os.stat(a).st_mtime_ns] for a in arqs or self.dois[1:]], 'plano': plano})):
            with open(self.nomes + '/' + a, 'w', encoding='utf-8') as f:
                json.dump(x, f)
        with open(self.nomes + '/.modelo', 'w') as f:
            f.write(modelo)

    def pede(self, **q):
        return self.m.part_cards_r_estado(None, q)

    def test_le_o_modelo_em_partes(self):
        r = self.pede(id=self.dois[0])
        m = r['modelo']
        self.assertEqual([t[0] for t in m['tensores']], ['token_embd.weight', 'blk.0.attn_q.weight', 'blk.1.attn_q.weight', 'blk.1.coisa_nova.weight'])
        self.assertEqual((m['arquitetura'], m['camadas'], m['tensores'][0][1:], r['erro']), ('qwen4exp', 2, ['Q8_0', [32, 4]], ''))
        self.assertEqual(m['cortes'], {'canais_qkv': 8192, 'canais_v': 4096, 'cabecas_v': 32, 'posto_hc': 256, 'canais_hc': 4})
        self.assertIsNone(self.pede(id=self.dois[0], marca=r['marca'])['modelo'])                    # nothing changed: the tensors are not sent again

    def test_medida_so_deste_modelo(self):
        g = {x['tipo']: x for x in self.pede(id=self.dois[0])['modelo']['medidas']}
        self.assertEqual(set(g), {'attn_q', 'token_embd'})                                           # a tensor without a test does not go in
        self.assertEqual((g['attn_q']['alvos'], g['attn_q']['lotes']['A']['atual'], g['attn_q']['erro']), (['blk.1.attn_q.weight'], 3, None))
        self.assertEqual((g['token_embd']['lotes'], g['token_embd']['erro']), ({}, 'caiu'))
        self.assertEqual(self.pede(id=self.outro)['modelo']['medidas'], [])
        self.medir('phi-Q4')                                                                         # the name matches, the measured file does not
        self.assertEqual(self.pede(id=self.outro)['modelo']['medidas'], [])
        self.medir()
        os.utime(self.dois[1], ns=(1, 1))                                                            # file replaced after the measurement
        self.assertEqual(self.pede(id=self.dois[0])['modelo']['medidas'], [])

    def test_sem_escolha_abre_o_carregado(self):
        with patch.object(self.m, '_dr_do_motor', lambda s: self.m._dr_ids([self.outro])):
            r = self.pede()
        self.assertEqual((r['id'], [m['carregado'] for m in r['modelos']]), (self.outro, [False, True]))

    def test_arquivo_ruim_avisa(self):
        with open(self.outro, 'r+b') as f:
            f.truncate(60)
        r = self.pede(id=self.outro)
        self.assertIsNone(r['modelo'])
        self.assertIn('não pôde ser lido', r['erro'])

    def test_fichas(self):
        F = self.m.part_cards_r_fichas(None, {})
        self.assertEqual({k: c['nome'] for k, c in F['fichas'].items()}, dict(self.papeis))
        self.assertTrue(all(c['medido'] is None for c in F['fichas'].values()))                      # a measurement never lives in the card
        for c in F['fichas'].values():
            for k in ('le', 'escreve', 'pegada', 'conta', 'esperado', 'cuidado'):
                self.assertTrue(c[k]['fonte'] and all(i in F['fontes'] for i in c[k]['fonte']), (c['nome'], k))

    def test_ver_nao_escreve(self):
        self.m.part_cards_ligar(srv)
        r = set(self.m.part_cards_rotas())
        self.assertFalse({'part_cards_estado', 'part_cards_fichas'} & (srv.SO_DONO | srv.ESCREVE))
        self.assertTrue(r - {'part_cards_estado', 'part_cards_fichas'} <= srv.SO_DONO)
        self.assertLessEqual(r, srv.SEM_TRAVA)

    # ------------------------------------------------------------ gerador
    def modelo_falso(self, modo='certo', espera=0):
        """Fake server in the OpenAI format: builds the card from the lines of the request itself. corrige: gets the first one wrong; teima: always gets it wrong."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        def ficha(pedido, ruim):
            uso = re.search(r'Linhas em que ele entra na conta: (\w+)', pedido)[1]
            linha = re.search(r'^' + uso + r'\| (.*)$', pedido, re.M)[1]
            tipo = re.search(r'^Tensor: (\S+)', pedido, re.M)[1]
            fs = [{'linha': 'Z99999' if ruim else uso, 'trecho': linha.strip()}]
            return {'nome': f'Papel de {tipo}', 'familia': 'Apoio', 'le': {'texto': 'O vetor que chega no bloco.', 'fontes': fs}, 'escreve': {'no_vetor': 'não', 'texto': 'Só ajusta a escala do que o bloco vai ler.', 'fontes': fs},
                    'pegada': {'tipo': 'nenhuma', 'texto': 'Não guarda nada.', 'fontes': fs}, 'conta': {'texto': 'saída = W · x', 'fontes': fs},
                    'esperado': {'mexe_em': 'a escala (multiplicar a peça inteira)', 'subir': 'A saída cresce.', 'descer': 'A saída diminui.', 'zerar': 'O bloco lê zero.', 'fontes': fs},
                    'cuidado': {'texto': 'Mexe em tudo o que o bloco lê.', 'fontes': fs}, 'nao_confirmado': []}


        def sobe(porta=0, modo='certo', espera=0):
            """(server, address). servidor.modo changes the behavior; servidor.pedidos stores the messages received."""
            class P(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    self.manda(json.dumps({'data': [{'id': 'modelo-de-mentira'}]}).encode())

                def manda(self, b):
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)

                def do_POST(self):
                    q = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    s.pedidos.append(q['messages'])
                    t = 'Aqui está {a ficha}:\n' + json.dumps(ficha(q['messages'][0]['content'], s.modo == 'teima' or s.modo == 'corrige' and len(q['messages']) == 1), ensure_ascii=False)
                    self.send_response(200)
                    self.end_headers()
                    try:
                        for i in range(0, len(t), 200):
                            self.wfile.write(b'data: ' + json.dumps({'choices': [{'delta': {'content': t[i:i + 200]}}]}).encode() + b'\n\n')
                            self.wfile.flush()
                            time.sleep(s.espera)
                        self.wfile.write(b'data: [DONE]\n\n')
                    except OSError:
                        s.cortados += 1
            s = ThreadingHTTPServer(('127.0.0.1', porta), P)
            s.modo, s.espera, s.pedidos, s.cortados = modo, espera, [], 0
            threading.Thread(target=s.serve_forever, daemon=True).start()
            return s, f'http://127.0.0.1:{s.server_address[1]}'


        s, u = sobe(0, modo, espera)
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        p = patch.object(srv, '_api', lambda: u)
        p.start()
        self.addCleanup(p.stop)
        return s

    MOTOR = {'src/models/qwen4exp_model/weights.cpp': '''
LayerWeights Layer(const std::string& p) {
  LayerWeights l;
  l.nova = Get(p + "coisa_nova.weight", 32, 4);
  l.solta = Get(p + "sem_uso.weight", 32, 4);
  const TensorRef junto = Get(p + "duas_juntas.weight", 32, 8);
  l.uma = Slice(junto, 0, 4);
  return l;
}
''', 'src/models/qwen4exp_model/reference.cpp': '''
void Escala(std::span<const float> w, std::span<const float> x, std::span<float> y) {
  for (int i = 0; i < 4; ++i) {
    y[i] = w[i] * x[i];
  }
}

void Bloco(const LayerWeights& l, std::span<const float> x) {
  Escala(l.nova, x, y);
  const auto* u = static_cast<const float*>(l.uma.data);
  y[0] += u[0];
}
''', 'src/models/outro_model/reference.cpp': '''
void Outro(const LayerWeights& l) {
  y = l.nova * 99;
}
''', 'tests/nova_test.cpp': 'void T() {\n  Escala(l.nova, a, b);\n}\n', 'src/llama-arch.cpp': '    { LLM_TENSOR_NOVA_NORM, "blk.%d.nova_norm" },\n',
             'src/models/phi9.cpp': '''
void phi9::load() {
        layer.nn = create_tensor(tn(LLM_TENSOR_NOVA_NORM, "weight", i), {n_embd}, 0);
}

phi9::graph::graph() {
    cur = build_norm(inpL,
            model.layers[il].nn, NULL,
            LLM_NORM_RMS, il);
}
'''}

    def motor(self, arqs=None):
        r = self.pasta + '/motor'
        for a, x in (arqs or self.MOTOR).items():
            os.makedirs(os.path.dirname(f'{r}/{a}'), exist_ok=True)
            with open(f'{r}/{a}', 'w', encoding='utf-8') as f:
                f.write(x)
        self.pc = self.pasta + '/pc'
        if not os.path.isdir(self.pc):
            shutil.copytree(self.m.PC_PASTA, self.pc)
            if os.path.exists(self.pc + '/geradas.json'):
                os.remove(self.pc + '/geradas.json')
            p = patch.object(self.m, 'PC_PASTA', self.pc)
            p.start()
            self.addCleanup(p.stop)
        return r

    def espera_job(self):
        for _ in range(400):
            if not self.m.PC_JOB['rodando']:
                return
            time.sleep(.02)
        self.fail('o gerador nao terminou')

    def gerar(self, **q):
        self.m.part_cards_r_gerar(None, {'id': self.dois[0], 'pasta': self.pasta + '/motor', **q})
        self.espera_job()
        return self.m.part_cards_r_fichas(None, {})['geradas']

    def test_busca_segue_o_fio(self):
        w = self.m._pc_escritor()
        c = w.Codigo(self.motor())
        self.assertNotIn('tests/nova_test.cpp', c.arqs)
        onde = lambda arq, t: {f'{os.path.basename(p)}:{c.arqs[p][i].strip()}' for p, i in w.procura(c, arq, t)['usos']}
        self.assertEqual(onde('qwen4exp', 'coisa_nova'), {'reference.cpp:Escala(l.nova, x, y);', 'reference.cpp:y[i] = w[i] * x[i];'})          # goes into the function, and never into the other architecture's code
        self.assertEqual(onde('qwen4exp', 'duas_juntas'), {'reference.cpp:const auto* u = static_cast<const float*>(l.uma.data);', 'reference.cpp:y[0] += u[0];'})
        self.assertEqual(onde('phi9', 'nova_norm'), {'phi9.cpp:model.layers[il].nn, NULL,'})                                               # estilo llama.cpp: nome -> simbolo -> campo
        for arq, t, frase in (('qwen4exp', 'nunca_vi', 'não aparece'), ('qwen4exp', 'sem_uso', 'não a conta'), ('phi9', 'coisa_nova', 'não a conta')):
            with self.assertRaisesRegex(w.SemCodigo, frase):
                w.procura(c, arq, t)

    def test_conferencia_recusa(self):
        w = self.m._pc_escritor()
        c, F = w.Codigo(self.motor()), self.m._pc_cards()
        a = w.procura(c, 'qwen4exp', 'coisa_nova')
        ts, pg = w.trechos(c, a), w.pegadas_de(F)
        texto, usos = w.pedido('coisa_nova', 'qwen4exp', [32, 4], a, ts, pg)
        por = {l.strip(): f'{t["letra"]}{n}' for t in ts for n, l in t['linhas'].items()}
        uso, fora = 'Escala(l.nova, x, y);', 'y[0] += u[0];'
        self.assertIn(por[uso], usos)
        self.assertIn(por[uso] + '|   ' + uso, texto)
        fonte = lambda l=uso, tr=None: [{'linha': por.get(l, l), 'trecho': l if tr is None else tr}]
        def boa(**k):
            q = {'nome': 'Escala nova', 'familia': 'Apoio', 'nao_confirmado': [], **{x: {'texto': 'Um texto.', 'fontes': fonte()} for x in ('le', 'escreve', 'pegada', 'conta', 'cuidado')},
                 'esperado': {'mexe_em': w.MEXE[0], 'subir': 'Cresce.', 'descer': 'Diminui.', 'zerar': 'Some.', 'fontes': fonte()}}
            q['escreve']['no_vetor'], q['pegada']['tipo'] = 'não', 'nenhuma'
            for x, v in k.items():
                q[x] = {**q[x], **v} if isinstance(v, dict) else v
            return w.confere(q, ts, usos, pg, ['Saída de palavras'])
        f, fontes, erros = boa()
        self.assertEqual(erros, [])
        self.assertEqual((fontes, f['conta']['fonte']), ([{'arquivo': 'src/models/qwen4exp_model/reference.cpp', 'linha': 9, 'trecho': uso}], [0]))
        for k, frase in (({'le': {'fontes': fonte('A9999')}}, 'não está no código'), ({'le': {'fontes': fonte(uso, 'y = inventado();')}}, 'não é o que está escrito'), ({'le': {'fontes': []}}, 'nenhuma linha'),
                         ({'conta': {'fontes': fonte(fora)}}, 'usa o tensor'), ({'cuidado': {'texto': 'Foi medido: cai 30%.'}}, 'nada foi medido'), ({'pegada': {'tipo': 'inventada'}}, 'opções'), ({'familia': 'X'}, 'opções'),
                         ({'nome': 'Saída de palavras'}, 'outra peça'), ({'esperado': {'zerar': ''}}, 'falta o texto'), ({'nao_confirmado': 'nada'}, 'lista'), ({'conta': None}, 'falta o campo'), ({'le': {'texto': 'x' * 300}}, 'longo')):
            self.assertTrue(any(frase in e for e in boa(**k)[2]), (k, frase))

    def test_gera_aprova_descarta(self):
        s = self.modelo_falso('corrige')
        self.motor()
        g = self.gerar(tipo='coisa_nova')
        x = g['qwen4exp|coisa_nova']
        self.assertEqual((x['estado'], x['tentativas'], x['escrita_por'], x['erros'], self.m.PC_JOB['erro']), ('rascunho', 2, 'modelo-de-mentira', [], ''))
        self.assertIn('Z99999 não está no código', s.pedidos[1][2]['content'])                          # the second attempt receives the reason for the refusal
        self.assertEqual({a: x['fontes'][0][a] for a in ('arquivo', 'linha')}, {'arquivo': 'src/models/qwen4exp_model/reference.cpp', 'linha': 9})
        self.assertNotIn('coisa_nova', self.m._pc_cards()['fichas'])                                    # the handwritten ones do not change
        q = {'chave': 'qwen4exp|coisa_nova', 'quando': x['quando']}
        with self.assertRaises(SystemExit):
            self.m.part_cards_r_aprovar(None, {**q, 'quando': 'outra hora'})
        arq = self.pasta + '/motor/src/models/qwen4exp_model/reference.cpp'
        with open(arq, encoding='utf-8') as f:
            certo = f.read()
        with open(arq, 'w', encoding='utf-8') as f:
            f.write('\n' + certo)
        with self.assertRaises(SystemExit):                                                             # the code moved by one line: the citation is no longer valid
            self.m.part_cards_r_aprovar(None, q)
        with open(arq, 'w', encoding='utf-8') as f:
            f.write(certo)
        self.m.part_cards_r_aprovar(None, q)
        self.assertEqual(self.m._pc_geradas()[q['chave']]['estado'], 'aprovada')
        with self.assertRaises(SystemExit):
            self.gerar(tipo='coisa_nova')                                                               # an approved one is not replaced without discarding it
        self.m.part_cards_r_descartar(None, q)
        self.assertEqual(self.m._pc_geradas(), {})

    def test_teimoso_e_recusado(self):
        s = self.modelo_falso('teima')
        self.motor()
        x = self.gerar(tipo='coisa_nova')['qwen4exp|coisa_nova']
        self.assertEqual((x['estado'], x['ficha'], len(s.pedidos)), ('recusada', None, 2))
        self.assertTrue(x['erros'])
        with self.assertRaises(SystemExit):
            self.m.part_cards_r_aprovar(None, {'chave': 'qwen4exp|coisa_nova', 'quando': x['quando']})

    def test_todas_e_sem_codigo(self):
        s = self.modelo_falso()
        self.motor()
        self.dois[1] = self.gguf('Qwen-Q8-00002-of-00002.gguf', ['blk.1.coisa_nova.weight', 'blk.1.nunca_vi.weight', 'blk.1.duas_juntas.weight'])
        g = self.gerar()
        self.assertEqual({k: x['estado'] for k, x in g.items()}, {'qwen4exp|coisa_nova': 'rascunho', 'qwen4exp|nunca_vi': 'sem código', 'qwen4exp|duas_juntas': 'rascunho'})
        self.assertEqual(len(s.pedidos), 2)                                                             # without code, the model is not even called
        self.gerar()
        self.assertEqual(len(s.pedidos), 2)                                                             # a finished draft is not redone

    def test_recusas_e_parar(self):
        s = self.modelo_falso(espera=.2)
        self.motor()
        for q in ({'tipo': 'attn_q'}, {'tipo': 'nao_existe'}, {'pasta': '/nao/existe'}, {'id': 'x'}):
            with self.assertRaises(SystemExit, msg=q):
                self.gerar(**q)
        with patch.object(self.m, '_dr_sessao', lambda: types.SimpleNamespace(modelo=self.dois[0], tensores={}, est={'editados': {'x': 1}})), self.assertRaises(SystemExit):
            self.gerar(tipo='coisa_nova')
        self.assertEqual((s.pedidos, pv.ocupado()), ([], ''))
        self.m.part_cards_r_gerar(None, {'id': self.dois[0], 'pasta': self.pasta + '/motor', 'tipo': 'coisa_nova'})
        self.assertIn('Fichas das peças', pv.ocupado())
        while not s.pedidos:
            time.sleep(.01)
        self.m.part_cards_r_parar(None, {})
        self.espera_job()
        self.assertEqual((self.m._pc_geradas(), self.m.PC_JOB['erro'], pv.ocupado()), ({}, '', ''))

    def test_modelo_fora_do_ar(self):
        self.motor()
        with patch.object(srv, '_api', lambda: 'http://127.0.0.1:9'):
            self.assertEqual(self.gerar(tipo='coisa_nova'), {})
        self.assertTrue(self.m.PC_JOB['erro'].startswith('O modelo não respondeu. Veja se há um modelo carregado'), self.m.PC_JOB['erro'])

    def test_pasta_sugerida_pela_arquitetura(self):
        outra = tempfile.mkdtemp()
        with open(outra + '/x.py', 'w') as f:
            f.write("ARQ = 'so_da_primeira'\n# parecida com 'outra_qualquer'\nX = 1  // 'outra_qualquer'\n")
        self.m._PC_PASTAS.clear()
        self.addCleanup(self.m._PC_PASTAS.clear)
        with patch.object(self.m, 'PC_MOTORES', (outra, '/nao/existe', self.pasta)):
            os.makedirs(outra + '/k', exist_ok=True)
            os.replace(outra + '/x.py', outra + '/k/x.py')
            self.assertEqual((self.m._pc_pasta('so_da_primeira'), self.m._pc_pasta('outra_qualquer')), (outra, self.pasta))


class CabecasDeAtencao(unittest.TestCase):
    """The Attention heads tab with a fake engine: what it stores, what it refuses and what only the owner can do."""

    def setUp(self):
        import model_tabs
        self.m, self.a = model_tabs, model_tabs._ah()
        self.pasta = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.sessao = None
        for alvo, k, v in ((self.a, 'READINGS', self.pasta), (self.a, 'MEASURES', os.path.join(self.pasta, 'medidas')), (self.a, 'alive', lambda: True), (self.m, '_dr_sessao', lambda: self.sessao)):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.m.AH_JOB.update(rodando=False, erro='')

    def pesos(self, n=5):
        w = np.random.default_rng(3).random((10, n, 16, n)) * np.tril(np.ones((n, n)))[None, :, None, :]
        w /= w.sum(-1, keepdims=True)
        return {c: w[i] for i, c in enumerate(range(3, 40, 4))}

    def recusa(self, fn, q, texto):
        with self.assertRaises(SystemExit) as e:
            fn(None, q)
        self.assertIn(texto, e.exception.msg)

    def espera(self):
        t = time.time()
        while self.m.AH_JOB['rodando'] and time.time() - t < 5:
            time.sleep(.01)

    def test_guarda_e_devolve_os_mesmos_pesos(self):
        import base64
        w, toks = self.pesos(), ['Era', ' uma', ' vez', ' um', ' rei']
        i = self.a.save('Era uma vez um rei', toks, w)
        r = self.m.attention_heads_r_ler(None, {'id': i})
        d, n = np.frombuffer(base64.b64decode(r['pesos']), '<u2') / 65535, 5
        self.assertEqual((len(d), r['tokens'], r['heads']), (10 * 16 * n * (n + 1) // 2, toks, 16))
        for k, c in enumerate(r['layers']):                       # the same position math the page does
            for t in range(n):
                for h in range(16):
                    p = 16 * (k * n * (n + 1) // 2 + t * (t + 1) // 2) + h * (t + 1)
                    self.assertLess(np.abs(d[p:p + t + 1] - w[c][t, h, :t + 1]).max(), 1e-5)

    def test_frase_ja_lida_nao_liga_o_motor(self):
        i = self.a.save('Era uma vez', ['Era', ' uma', ' vez'], self.pesos(3))
        with patch.object(self.a, 'scan', side_effect=AssertionError):
            self.assertEqual(self.m.attention_heads_r_escanear(None, {'texto': ' Era uma vez '}), {'ok': True, 'ja': i})

    def test_duas_leituras_no_mesmo_segundo(self):
        a, b = (self.a.save(t, ['x', ' y'], self.pesos(2), 1.0) for t in ('x y', 'z y'))
        self.assertNotEqual(a, b)
        self.assertEqual(len(self.m.attention_heads_r_estado(None, {})['leituras']), 2)

    def test_recusas(self):
        f = self.m.attention_heads_r_escanear
        self.recusa(f, {'texto': 'oi'}, 'duas palavras')
        self.recusa(f, {'texto': 'a ' * 900}, 'longa demais')
        self.recusa(self.m.attention_heads_r_ler, {'id': '../x'}, 'não existe')
        self.sessao = SimpleNamespace(est={'editados': {'blk.0.x': 1}})
        self.recusa(f, {'texto': 'uma frase'}, 'pesos editados')
        self.assertFalse(self.m.AH_JOB['rodando'])

    def test_escaneia_segura_a_reserva_e_solta(self):
        visto = []

        def scan(texto, passo):
            passo('engine', 55)
            visto.append((texto, pv.ocupado(), self.m.AH_JOB['passo']))
            return 'nova'
        with patch.object(self.a, 'scan', scan):
            self.m.attention_heads_r_escanear(None, {'texto': 'uma frase'})
            self.espera()
        self.assertEqual(visto[0][0], 'uma frase')
        self.assertIn('Cabeças de atenção', visto[0][1])
        self.assertIn('55 s', visto[0][2])
        self.assertEqual((pv.ocupado(), self.m.attention_heads_r_estado(None, {})['nova']), ('', 'nova'))

    def test_motor_ocupado_vira_recado(self):
        def scan(texto, passo):
            raise self.a.Refused('Outro teste está usando a placa de vídeo.')
        with patch.object(self.a, 'scan', scan):
            self.m.attention_heads_r_escanear(None, {'texto': 'uma frase'})
            self.espera()
        self.assertEqual(self.m.AH_JOB['erro'], 'Outro teste está usando a placa de vídeo.')
        self.assertEqual(pv.ocupado(), '')

    def test_captura_que_nao_fecha_nao_e_guardada(self):
        import attention_capture as ac
        n = 3
        q = np.random.default_rng(1).standard_normal((n, 16, 256)).astype(np.float32)
        k = np.random.default_rng(2).standard_normal((n, 2, 256)).astype(np.float16)
        camada = ac.Layer(layer=3, flags=0, heads=16, kv_heads=2, head_dim=256, first_row=0, start=0, q=q, keys=k)
        c = SimpleNamespace(sparse=False, start=0, rows=n, token=9, layers=[camada])
        self.assertEqual(self.a.checked(c, [7, 8, 9])[3].shape, (n, 16, n))
        for ruim in ({'token': 1}, {'rows': 4}, {'sparse': True}):
            self.assertRaises((RuntimeError, ValueError), self.a.checked, SimpleNamespace(**{**vars(c), **ruim}), [7, 8, 9])

    def test_parar_enquanto_liga(self):
        self.a.STOP.clear()
        with self.a.LOCK, patch.object(self.a, 'down', side_effect=AssertionError):       # turning on: only reports, who goes down and who went up
            self.m.attention_heads_r_desligar(None, {})
        self.assertTrue(self.a.STOP.is_set())

    def test_so_o_dono_escaneia(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        self.m.attention_heads_ligar(s)
        self.assertEqual(s.SO_DONO, {'attention_heads_escanear', 'attention_heads_medir', 'attention_heads_desligar'})

    def motor(self, conta=True, repete=True):
        """Fake engine: head 3 takes the chance of 'gaveta' from 0.9 to 0.2 and changes the answer; the others change nothing."""
        est = {'seq': 0, 'off': '', 'passos': 0, 'hits': 0, 'normais': 0, 'pedidos': []}

        def control(**k):
            est['seq'] += 1
            est['off'] = k.get('heads_off', '')
            return est['seq']

        def ask(texto, n):
            est['passos'] += n
            est['hits'] += n if est['off'] and conta else 0
            est['pedidos'].append((texto, est['off']))
            sem = est['off'].endswith(':3')
            est['normais'] += not est['off'] and n > 1
            t = [' mesa', '.'] if sem else [' gaveta', '.'] if repete or est['normais'] < 2 else [' sala', '.']
            return ''.join(t), t, [{' gaveta': .2, ' mesa': .7, ' x': .05} if sem else {' gaveta': .9, ' mesa': .05, ' x': .01}]
        st = lambda: {'error': '', 'seq': str(est['seq']), 'heads_off': '1' if est['off'] else '0', 'passes_seen': str(est['passos']), 'heads_off_hits': str(est['hits'])}
        for k, v in (('control', control), ('ask', ask), ('status', st)):
            p = patch.object(self.a, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.a.state['on'] = True
        self.addCleanup(self.a.state.update, on=False)
        return est

    def leitura(self):
        i = self.a.save('A chave esta na', ['A', ' chave', ' esta', ' na'], self.pesos(4))
        return next(r for r in self.a.readings() if r['id'] == i)

    def test_mede_cada_cabeca_contra_a_resposta_normal(self):
        est, r = self.motor(), self.leitura()
        self.m.attention_heads_r_medir(None, {'id': r['id'], 'camada': 27})
        self.espera()
        self.assertEqual(self.m.AH_JOB['erro'], '')
        m = self.m.attention_heads_r_ler(None, {'id': r['id']})['medidas'][27]
        self.assertEqual((m['answer'], m['words'], len(m['heads'])), (' gaveta.', [' gaveta', '.'], 16))
        self.assertAlmostEqual(m['heads'][3]['change'], .7)
        self.assertEqual((m['heads'][3]['text'], m['chances'][0], m['heads'][3]['chances'][0]), (' mesa.', .9, .2))
        self.assertEqual([h['change'] for i, h in enumerate(m['heads']) if i != 3], [0] * 15)
        self.assertEqual({o for _, o in est['pedidos']}, {''} | {'27:%d' % h for h in range(16)})
        self.assertIn(('A chave esta na gaveta', '27:3'), est['pedidos'])         # a mesma palavra antes, dos dois lados
        self.assertEqual(est['off'], '')                                          # nenhuma cabeca fica desligada
        n = len(est['pedidos'])
        self.assertEqual(self.m.attention_heads_r_medir(None, {'id': r['id'], 'camada': 27}), {'ok': True, 'ja': True})
        self.assertEqual(len(est['pedidos']), n)

    def test_medida_que_nao_vale_nao_e_guardada(self):
        for ruim in ({'conta': False}, {'repete': False}):
            est, r = self.motor(**ruim), self.leitura()
            with self.assertRaisesRegex(self.a.Refused, 'não foi guardada'):
                self.a.measure(r, 27, lambda *a: None)
            self.assertEqual((self.a.measures(r['id']), est['off']), ({}, ''))

    def test_parar_no_meio_da_medida(self):
        est, r = self.motor(), self.leitura()
        with self.assertRaises(self.a.Refused):
            self.a.measure(r, 27, lambda o, n: n == 5 and self.a.STOP.set())
        self.assertEqual((self.a.measures(r['id']), est['off'], self.a.LOCK.locked()), ({}, '', False))

    def test_medir_recusa(self):
        r = self.leitura()
        self.recusa(self.m.attention_heads_r_medir, {'id': 'x', 'camada': 27}, 'não existe')
        self.recusa(self.m.attention_heads_r_medir, {'id': r['id'], 'camada': 5}, 'não tem cabeças')
        self.sessao = SimpleNamespace(est={'editados': {'blk.0.x': 1}})
        self.recusa(self.m.attention_heads_r_medir, {'id': r['id'], 'camada': 27}, 'pesos editados')

    def test_mudanca(self):
        c = self.a.change
        self.assertEqual(c({'a': .6, 'b': .4}, {'a': .6, 'b': .4}), 0)
        self.assertAlmostEqual(c({'a': .9, 'b': .1}, {'a': .2, 'b': .8}), .7)
        self.assertAlmostEqual(c({'a': .5, 'b': .3}, {'a': .5, 'c': .3}), 0)      # whoever is missing from the list may have up to its lowest value: does not invent a change

    def test_rotas_sem_trava(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        self.m.attention_heads_ligar(s)
        self.assertEqual(s.SEM_TRAVA, set(self.m.attention_heads_rotas()))


class AbaCriatividade(unittest.TestCase):
    """The Creativity tab with a fake model: the test loop, what it refuses, the push and who is allowed."""

    ACHA = 'RESULTADO: encher A; passar A para B; encher A; passar A para B = 1'        # jugs of 3 and 5: on the fourth move A is left with 1
    ERRA = 'RESULTADO: encher B; passar B para A = 2'

    def setUp(self):
        import model_tabs
        self.m, self.c, self.a = model_tabs, model_tabs._cv(), model_tabs._ah()
        self.pasta = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.sessao = SimpleNamespace(est={'editados': {}})
        for alvo, k, v in ((self.c, 'LAST', os.path.join(self.pasta, 'last.json')), (self.c, 'REST', 0), (self.m, '_dr_sessao', lambda: self.sessao), (self.m, 'CV_SRV', SimpleNamespace(_api=lambda: 'x'))):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.c.state.update(run=None, read=False, main=0.0)
        self.c.STOP.clear()
        self.m.CV_JOB.update(rodando=False, erro='')

    def modelo(self, textos):
        fila, pedidos = list(textos), []

        def write(pergunta, forca):
            pedidos.append((pergunta, forca))
            return fila.pop(0) if len(fila) > 1 else fila[0], True
        return SimpleNamespace(write=write), pedidos

    def roda(self, textos, meta=1, empurra=False):
        m, pedidos = self.modelo(textos)
        p = {'family': 'jugs', 'solvable': True, **self.c.puzzles.two_jugs(3, 5, meta)}
        ditos = []
        self.c.solve(p, m, empurra, ditos.append, self.c.STOP.is_set)
        return self.c.state['run'], pedidos, ditos

    def recusa(self, q, texto):
        with self.assertRaises(SystemExit) as e:
            self.m.creativity_r_rodar(None, q)
        self.assertIn(texto, e.exception.msg)

    def espera(self):
        t = time.time()
        while self.m.CV_JOB['rodando'] and time.time() - t < 5:
            time.sleep(.01)

    def test_acha_retrabalha_e_entrega(self):
        r, pedidos, ditos = self.roda([self.ERRA, self.ACHA])
        self.assertEqual((r['tries'][0]['hit'], r['tries'][1]['hit'], r['answer']['label'], len(r['best'])), (None, 3, 'solved', 4))
        self.assertIn('já resolve', pedidos[2][0])                # the finding comes back to be reworked: it does not cut
        self.assertIn('resposta final', pedidos[-1][0])
        self.assertEqual(ditos, [*range(1, len(r['tries']) + 1), 0])
        self.assertLess(r['curve'][-1][0], self.c.sa.duality.FLOOR)
        self.assertEqual(self.c.last()['answer']['label'], 'solved')
        self.assertEqual(json.load(open(self.c.LAST, encoding='utf-8'))['tries'][1]['hit'], 3)

    def test_sempre_para(self):
        r, pedidos, _ = self.roda(['não sei'])
        self.assertLessEqual(len(r['tries']), self.c.sa.ROUNDS + 1)
        self.assertEqual((r['answer']['label'], r['best']), ('other', None))
        self.assertFalse(self.roda([self.ERRA], meta=9)[0]['possible'])

    def test_mesma_conta_do_teste(self):
        r, pedidos, _ = self.roda([self.ERRA, self.ERRA, self.ACHA], empurra=True)
        c, quer = self.c.sa.Circuit(), [0.0]
        for t in r['tries']:
            c.feed(t)
            quer.append(c.drive)
        self.assertEqual([f for _, f in pedidos[:-1]], quer[:-1])     # each attempt is pushed with the curiosity that is left; the first one and the delivery are not
        self.assertEqual(pedidos[-1][1], 0.0)

    def test_pulso_enfraquece_e_some(self):
        feito, pasta = [], self.pasta

        class Motor:
            TAP, state = pasta, {'used': 0}

            def control(self, **k):
                feito.append((k['op'], float(np.abs(np.fromfile(os.path.join(pasta, 'inject.bin'), '<f4')).max()) if k['op'] == 'add' else 0))

            def post(self, rota, d):
                if rota == '/apply-template':
                    return {'prompt': 'P'}
                feito.append((d['prompt'], d['max_tokens']))
                return {'choices': [{'text': 'x', 'finish_reason': 'length' if d['max_tokens'] < 100 else 'stop'}]}
        v = np.zeros(8192, 'f4')
        v[:64] = np.linspace(-1, 1, 64)
        np.save(pasta + '/push.npy', v)
        with patch.object(self.c, 'HERE', pasta):
            p = self.c.Pushed(Motor())
        self.assertEqual((p.write('q', .5), len(p.vector), int((p.vector != 0).sum())), (('xxxxx', True), 8192, 64))
        topo = float(np.abs(p.vector).max()) * .5
        self.assertEqual([round(v / topo, 3) for o, v in feito if o == 'add'], [1, .75, .5, .25])
        self.assertEqual([x for x in feito if x[0].startswith('P')], [('P', 8), ('Px', 8), ('Pxx', 8), ('Pxxx', 8), ('Pxxxx', self.c.LENGTH)])
        self.assertEqual(feito[-2][0], 'off')                       # the rest of the text comes out without a push
        with open(os.path.join(pasta, 'status'), 'w') as f:
            f.write('seq 9\nerror bad layer\n')
        self.assertRaises(RuntimeError, p.write, 'q', .5)

    def test_recusas(self):
        self.recusa({'a': 5, 'b': '', 'meta': 6}, 'três números')
        self.recusa({'a': 5, 'b': 0, 'meta': 6}, '1 a 99')
        self.sessao.est['editados'] = {'blk.0.x': 1}
        self.recusa({'a': 5, 'b': 13, 'meta': 6, 'empurrao': True}, 'pesos editados')
        self.sessao = None
        self.recusa({'a': 5, 'b': 13, 'meta': 6}, 'Nenhum modelo')
        self.assertFalse(self.m.CV_JOB['rodando'])

    def test_roda_segura_a_reserva_solta_e_para(self):
        visto = []

        with open(self.c.LAST, 'w') as f:
            f.write('{"velha": 1}')
        self.assertEqual(self.m.creativity_r_estado(None, {})['rodada'], {'velha': 1})

        def start(tam, meta, empurra, api, a, diz):
            self.assertIsNone(self.m.creativity_r_estado(None, {})['rodada'])      # the old run leaves the screen when the new one starts
            diz('engine 12')
            visto.append((tam, meta, empurra, pv.ocupado(), self.m.CV_JOB['passo']))
            self.m.creativity_r_parar(None, {})
            if self.c.STOP.is_set():
                raise self.c.Stopped
        with patch.object(self.c, 'start', start):
            self.m.creativity_r_rodar(None, {'a': '5', 'b': '13', 'meta': '6'})
            self.espera()
        self.assertEqual(visto[0][:3], ((5, 13), 6, False))
        self.assertIn('Criatividade', visto[0][3])
        self.assertIn('12 s', visto[0][4])
        self.assertEqual((pv.ocupado(), self.m.CV_JOB['erro']), ('', 'Parado.'))
        self.assertTrue(self.a.STOP.is_set())
        self.a.STOP.clear()

    def test_parar_sem_rodar_nao_mexe_na_outra_aba(self):
        self.a.STOP.clear()
        self.m.creativity_r_parar(None, {})
        self.assertFalse(self.a.STOP.is_set())

    def test_espera_so_pelo_proprio_uso(self):
        ditos, self.c.state['main'] = [], time.time() - 74.5
        a = SimpleNamespace(busy=lambda: 'O modelo principal respondeu alguém no último minuto. Tente daqui a pouco.')
        self.c.wait_for_us(a, ditos.append)
        self.assertEqual(ditos, ['wait'])
        self.c.state['main'] = 0.0
        self.c.wait_for_us(a, ditos.append)
        self.assertEqual(ditos, ['wait'])                           # it was in use by someone else: the engine is what refuses, at that moment

    def test_so_o_dono_roda(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set(), _api=lambda: 'x')
        self.m.creativity_ligar(s)
        self.assertEqual(s.SO_DONO, {'creativity_rodar', 'creativity_parar'})
        self.assertEqual(s.SEM_TRAVA, set(self.m.creativity_rotas()))


class ManualDoModelo(unittest.TestCase):
    """The Model manual tab with a toy GGUF: the structure comes only from the tensors, the order only from the code, the measurement only from this file."""
    V, m = 64, model_tabs

    def setUp(self):
        self.t = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.t, True)
        shutil.copytree(self.m.PC_PASTA, self.t + '/pc')
        with open(self.t + '/pc/geradas.json', 'w') as f:
            f.write('{}')
        self.lista, ah = [], types.SimpleNamespace(MODEL='/nada', readings=lambda: [], measures=lambda i: {})
        self.ah = ah
        for alvo, k, v in ((self.m, 'model_manual_SRV', srv), (self.m, 'diff_repair_SRV', srv), (self.m, '_modelos', lambda: self.lista), (self.m, '_dr_sessao', lambda: None), (self.m, 'PC_PASTA', self.t + '/pc'), (self.m, '_ah', lambda: ah),
                           (self.m, 'DM_PASTA', self.t + '/dm'), (self.m, 'DR_PASTA', self.t + '/dr'), (self.m, 'MT_PASTA', self.t + '/mt'), (tabs, 'tensor_names_PASTA', self.t + '/nomes'), (tabs, 'tensor_names_ARQ', self.t + '/nomes/nomes.json')):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.m._MM_LIDOS.clear()

    def gguf(self, nome, arq, tensores, **meta):
        """F32 tensors with the given shape; the header fields without the architecture name."""
        t = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
        kv = [('general.architecture', struct.pack('<I', 8) + t(arq))] + [(f'{arq}.{k}', struct.pack('<IIQ', 9, 4, len(v)) + struct.pack(f'<{len(v)}I', *v) if isinstance(v, list) else struct.pack('<II', 4, v)) for k, v in meta.items()]
        b, off = b'GGUF' + struct.pack('<IQQ', 3, len(tensores), len(kv)) + b''.join(t(k) + v for k, v in kv), 0
        for n, d in tensores:
            b += t(n) + struct.pack('<I', len(d)) + struct.pack(f'<{len(d)}Q', *d) + struct.pack('<IQ', 0, off)
            off += -(-4 * math.prod(d) // 32) * 32
        a = os.path.join(self.t, nome)
        with open(a, 'wb') as f:
            f.write(b + bytes(-len(b) % 32 + off))
        self.lista.append({'id': a, 'nome': nome[:-5], 'gb': 0, 'tam': os.path.getsize(a)})
        return a

    def misto(self, nome='misto.gguf', camadas=5, **meta):
        """A small qwen4exp: attention only in 2, PLE only in 1, 6 experts."""
        v, ts = self.V, [['token_embd.weight', [self.V, 100]], ['per_layer_token_embd.weight', [16, 50]], ['output.weight', [self.V, 100]], ['output_hc_norm.weight', [self.V * 3]]]
        for c in range(camadas):
            ts += [[f'blk.{c}.{t}', d] for t, d in ([('attn_q.weight', [v, 64]), ('attn_k.weight', [v, 16]), ('attn_v.weight', [v, 24]), ('attn_output.weight', [64, v])] if c == 2 else
                   [('ssm_a', [4]), ('ssm_dt.bias', [4]), ('ssm_conv1d.weight', [3, 32]), ('attn_qkv_gate.weight', [v, 48]), ('ssm_out.weight', [16, v])])]
            ts += [[f'blk.{c}.{t}', d] for t, d in (('ffn_gate_exps.weight', [v, 8, 6]), ('ffn_up_exps.weight', [v, 8, 6]), ('ffn_down_exps.weight', [8, v, 6]), ('ffn_gate_inp.weight', [v, 6]), ('ffn_up_shexp.weight', [v, 8]))]
        ts += [['blk.1.ple_key.weight', [v, v]], ['blk.1.ple_conv1d.weight', [5, 8]]]
        return self.gguf(nome, 'qwen4exp', ts, **{'block_count': camadas, 'embedding_length': v, 'expert_count': 6, 'expert_used_count': 2, 'hyper_connection.count': 3, 'ssm.state_size': 8, 'ple.ngram_size': 2, **meta})

    def pede(self, a, **q):
        r = self.m.model_manual_r_estado(None, {'id': a, **q})
        return r['manual'] if not q and not r['erro'] else r

    def test_estrutura_sai_dos_tensores(self):
        M = self.pede(self.misto())
        f = M['fatos']
        self.assertEqual((f['camadas'], f['atencao'], f['ssm'], f['ple'], len(f['moe'])), (5, [2], [0, 1, 3, 4], [1], 5))
        self.assertEqual((f['especialistas'], f['usados'], f['comum'], f['canais'], f['vetor'], f['vocabulario'], f['contexto']), (6, 2, True, 3, 64, 100, None))      # no context in the header: None, never an assumed number
        self.assertEqual([t['nome'] for t in M['tipos']], ['SSM + especialistas', 'Atenção + especialistas'])
        self.assertEqual(sum(b for _, b in M['disco']), f['bytes'])
        self.assertEqual({d['campo']: d['arquivo'] for d in M['diferente']}, {'expert_used_count': 2, 'hyper_connection.count': 3, 'ple.ngram_size': 2})                  # the cards cite 8, 4 and 3

    def test_cabecalho_errado_nao_manda(self):
        M = self.pede(self.misto(expert_count=99, full_attention_interval=4, block_count=9))
        self.assertEqual((M['fatos']['especialistas'], M['fatos']['esp_cabecalho'], M['fatos']['atencao']), (6, 99, [2]))
        self.assertEqual([c['tipo'] for c in M['camadas']][5:], ['Sem peças no arquivo'] * 4)
        M = self.pede(self.gguf('porcamada.gguf', 'llama', [['blk.0.attn_q.weight', [8, 8]]], block_count=1, **{'attention.head_count': [4, 2]}))
        self.assertEqual(M['fatos']['cabecas'], 'lista')

    def test_ordem_vem_do_codigo(self):
        M = self.pede(self.misto())
        self.assertEqual([p['id'] for p in M['passos']], ['entrada', 'ple', 'ssm', 'atencao', 'moe', 'saida'])                                                             # without the channels, which this file does not have
        ssm = next(p for p in M['passos'] if p['id'] == 'ssm')
        self.assertEqual([(x['tipo'], x['dentro']) for x in ssm['pecas']], [('attn_qkv', 'attn_qkv_gate'), ('attn_gate', 'attn_qkv_gate'), ('ssm_conv1d', ''), ('ssm_a', ''), ('ssm_dt.bias', ''), ('ssm_out', '')])
        self.assertTrue(all(x['fonte']['linha'] and x['ficha']['estado'] == 'conferida' for x in ssm['pecas']))
        self.assertEqual((ssm['camadas'], ssm['conferida']), ([0, 1, 3, 4], True))

    def test_guardado(self):
        g = {x['nome']: x for x in self.pede(self.misto())['guarda']}
        self.assertEqual((g['cache KV']['uma'], g['cache KV']['todas'], g['cache KV']['camadas']), (40, 40, [2]))                                                          # 16 from the key + 24 from the value
        self.assertEqual((g['trilha do estado']['uma'], g['trilha do estado']['todas'], g['trilha do estado']['projecoes']), (4 * 8 * 8, 4 * 4 * 64, 2))
        self.assertEqual((g['histórico do PLE']['uma'], g['histórico do PLE']['camadas']), ((5 - 1) * 2, [1]))
        self.assertNotIn('cache do índice', g)

    def test_arquitetura_desconhecida(self):
        M = self.pede(self.gguf('nova.gguf', 'nova', [['token_embd.weight', [8, 20]]] + [[f'blk.{c}.{t}.weight', [8, 8]] for c in (0, 1) for t in ('attn_qkv', 'attn_norm', 'ffn_up', 'coisa')], block_count=2))
        self.assertIsNone(M['motor'])
        self.assertEqual((M['guarda'], M['laco'], M['atado']), ([], None, None))
        self.assertFalse(any(p['conferida'] or p['faz'] for p in M['passos']))
        por = {p['id']: [(x['tipo'], x['ficha']['estado']) for x in p['pecas']] for p in M['passos']}
        self.assertEqual(por['atencao'], [('attn_qkv', 'outra')])                                    # without ssm_*, attn_qkv and attention; the card is for another architecture's SSM
        self.assertEqual((por['outras'], por['ajustes']), ([('coisa', 'sem')], [('attn_norm', 'sem')]))
        self.assertNotIn('conta', next(x for p in M['passos'] for x in p['pecas'] if x['tipo'] == 'attn_qkv')['ficha'])

    def test_peca_fora_da_ordem_aparece(self):
        M = self.pede(self.gguf('extra.gguf', 'llama', [['blk.0.attn_q.weight', [8, 8]], ['blk.0.attn_q.bias', [8]], ['blk.1.nextn.eh_proj.weight', [8, 8]]], block_count=2))
        self.assertEqual([(p['id'], p['conferida'], [x['tipo'] for x in p['pecas']]) for p in M['passos']], [('atencao', True, ['attn_q']), ('fora_atencao', False, ['attn_q.bias']), ('fora_outras', False, ['nextn.eh_proj'])])
        self.assertEqual(M['camadas'][1]['tipo'], 'Camada extra (nextn)')

    def test_ficha_gerada(self):
        a, F = self.gguf('g.gguf', 'llama', [['blk.0.attn_norm.weight', [8]]], block_count=1), self.m._pc_cards()['fichas']['output']
        ficha = {k: ({**v, 'fonte': [0]} if isinstance(v, dict) and 'fonte' in v else v) for k, v in F.items()}
        g = {'llama|attn_norm': {'estado': 'rascunho', 'tipo': 'attn_norm', 'arquitetura': 'llama', 'pasta': '/x/llama/src', 'quando': '27/12/2026 10:00', 'ficha': ficha, 'fontes': [{'arquivo': 'a.cpp', 'linha': 3, 'trecho': 't'}]}}
        for estado in ('rascunho', 'aprovada'):
            g['llama|attn_norm']['estado'] = estado
            with patch.object(self.m, '_pc_geradas', lambda: g):
                x = self.pede(a)['passos'][0]['pecas'][0]['ficha']
            self.assertEqual((x['estado'], x['linhas']), (estado, [{'motor': 'llama/src', 'arquivo': 'a.cpp', 'linha': 3, 'trecho': 't'}]))
        self.assertEqual(self.pede(a)['passos'][0]['pecas'][0]['ficha'], {'estado': 'sem', 'nome': ''})

    def grava(self, onde, x):
        os.makedirs(os.path.dirname(os.path.join(self.t, onde)), exist_ok=True)
        with open(os.path.join(self.t, onde), 'w', encoding='utf-8') as f:
            json.dump(x, f)

    def test_medidas_so_deste_arquivo(self):
        a, b = self.misto(), self.misto('outro.gguf')
        agora = time.time()
        for x in (a, b):
            os.utime(x, (agora - 100, agora - 100))
        muta = lambda c, q: {'tensor': f'blk.{c}.attn_q.weight', 'kind': 'attn_q.weight', 'layer': c, 'reference_drop': q}
        rel = {'clean': {'reference_right': 9, 'reference_items': 10}, 'mutants': [muta(2, 4), muta(1, 0)]}
        for i, (nome, quando) in enumerate((('misto.gguf', agora), ('misto.gguf', agora - 500), ('misto', agora))):       # good; from before the file changed; without naming the file
            self.grava(f'dm/runs/r{i}/pedido.json', {'inicio': quando, 'modelo': nome})
            self.grava(f'dm/runs/r{i}/report.json', rel)
        self.grava('mt/effect_test/' + time.strftime('%Y%m%d-%H%M%S', time.localtime(agora)) + '.json', {'modelo': 'misto.gguf', 'vezes': 0, 'quando': '27/12 10:00', 'veredito': {'pecas': [{'nome': 'blk.0.ssm_out.weight', 'texto': 3, 'n': 7}]}})
        self.ah.MODEL, self.ah.readings, self.ah.measures = a, lambda: [{'id': 'x', 'when': agora, 'text': 'oi'}], lambda i: {2: {'heads': [{'change': .1}, {'change': .5}, {'change': .2}]}}
        M = self.pede(a)
        x = M['medidas']['damage_map']
        self.assertEqual([(y['pecas'], y['camadas'], y['antes'], y['depois'], y['de'], y['defeitos'], y['quebrou'], y['juntas']) for y in x], [(['attn_q'], [1, 2], 9, 5, 10, 2, 1, False)])
        self.assertEqual([y['nome'] for y in M['fora']], ['misto'])
        self.assertEqual([(y['pecas'], y['camadas'], y['mudou'], y['de']) for y in M['medidas']['effect_test']], [(['ssm_out'], [0], 3, 7)])
        self.assertEqual([(y['camadas'], y['cabeca'], y['mudanca'], y['meio'], y['cabecas']) for y in M['medidas']['attention_heads']], [([2], 1, .5, .2, 3)])
        self.assertNotIn('attn_q', M['sem_medida'])
        self.assertIn('attn_k', M['sem_medida'])
        self.assertEqual((self.pede(b)['medidas'], self.pede(b)['com_medida']), ({}, 0))              # the other file, identical inside, inherits nothing
        os.utime(a, (agora + 50, agora + 50))
        self.assertEqual(self.pede(a)['medidas'], {})                                                 # the file changed after the measurement

    def test_nome_repetido_nao_recebe_medida_por_nome(self):
        a = self.misto()
        os.utime(a, (1, 1))
        self.grava('dm/runs/r/pedido.json', {'inicio': time.time(), 'modelo': 'misto.gguf'})
        self.grava('dm/runs/r/report.json', {'clean': {'reference_right': 1, 'reference_items': 1}, 'mutants': [{'kind': 'output.weight', 'layer': None, 'reference_drop': 0}]})
        self.assertIn('damage_map', self.pede(a)['medidas'])
        self.lista.append({'id': '/outra/misto.gguf', 'nome': 'misto-2', 'gb': 0, 'tam': 1})
        self.assertNotIn('damage_map', self.pede(a)['medidas'])

    def test_marca_e_erros(self):
        a = self.misto()
        r = self.m.model_manual_r_estado(None, {'id': a})
        self.assertIsNone(self.pede(a, marca=r['marca'])['manual'])
        self.assertTrue(self.pede(a, marca='velha')['manual'])
        ruim = os.path.join(self.t, 'ruim.gguf')
        with open(ruim, 'wb') as f:
            f.write(b'GGUF' + struct.pack('<IQQ', 3, 9, 9) + b'x')
        self.lista.append({'id': ruim, 'nome': 'ruim', 'gb': 0, 'tam': 1})
        r = self.m.model_manual_r_estado(None, {'id': ruim})
        self.assertEqual((r['manual'], r['erro']), (None, 'O manual deste arquivo não pôde ser montado: o cabeçalho está incompleto.'))
        self.lista.clear()
        self.assertEqual(self.m.model_manual_r_estado(None, {})['erro'], 'Não achei nenhum modelo no disco.')

    def test_ordem_inteira_e_com_fonte(self):
        with open(os.path.join(self.m.MM_PASTA, 'order.json'), encoding='utf-8') as f:
            O = json.load(f)['arquiteturas']
        F = self.m._pc_cards()['fichas']
        self.assertEqual(set(O), {a for c in F.values() for a in c['conferida_em']})                  # the same architectures as the cards
        for a, x in O.items():
            pecas = [y for p in x['passos'] for y in p['pecas']]
            self.assertEqual(len({y['tipo'] for y in pecas}), len(pecas), a)
            self.assertEqual({t for t, c in F.items() if a in c['conferida_em']} - {y['tipo'] for y in pecas}, set(), a)      # every part with a card has a place
            for y in [x['laco'], x['atado'], *(p['chamada'] for p in x['passos']), *(y['fonte'] for y in pecas), *(g['fonte'] for g in x['guarda'].values())]:
                self.assertTrue(y['arquivo'] and y['linha'] and y['trecho'])
            linhas = [p['chamada']['linha'] for p in x['passos'] if p['onde'] in ('camada', 'mistura') and p['id'] not in ('ssm', 'atencao')]
            self.assertEqual(linhas, sorted(linhas), a)

    def test_rota_livre(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        with patch.object(self.m, 'model_manual_SRV', None):
            self.m.model_manual_ligar(s)
        self.assertEqual((s.SEM_TRAVA, s.SO_DONO, 'model_manual_estado' in srv.ROTAS), ({'model_manual_estado'}, set(), True))


class MapaDoRastro(unittest.TestCase):
    """The Trail map tab with small files made on the spot: the math, the shapes read from the file, the refusals and what gets stored."""

    def setUp(self):
        self.pasta, self.processo = tempfile.mkdtemp(), model_tabs._mt_processo
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.srv, self.ms = SimpleNamespace(SES={}, SEM_TRAVA=set(), SO_DONO=set()), {}
        for alvo, k, v in ((model_tabs, 'RM_PASTA', self.pasta + '/rm'), (model_tabs, 'retention_map_SRV', self.srv), (tabs, '_insp_modelos', lambda: self.ms), (model_tabs, '_mt_processo', lambda f, fn, *a: self.sai(*a))):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        model_tabs.RM_FALTA.clear()
        model_tabs.MT_JOB['retention_map'].update(rodando=False, erro='')
        tabs.model_inspection_JOB.update(rodando=False, parou=False, proc=None)

    def arquivo(self, nome, pecas):
        """pecas: {name: matrix}; F32 only."""
        s, cab, corpo = (lambda x: struct.pack('<Q', len(x)) + x.encode()), b'', b''
        for n, x in pecas.items():
            x = np.asarray(x, '<f4')
            cab += s(n) + struct.pack(f'<I{x.ndim}Q', x.ndim, *x.shape[::-1]) + struct.pack('<IQ', 0, len(corpo))
            corpo += x.tobytes() + bytes(-x.nbytes % 32)
        cab = b'GGUF' + struct.pack('<IQQ', 3, len(pecas), 0) + cab
        a = os.path.join(self.pasta, nome + '.gguf')
        open(a, 'wb').write(cab + bytes(-len(cab) % 32) + corpo)
        self.ms[nome] = {'id': a, 'nome': nome, 'gb': 0, 'tam': os.path.getsize(a)}
        return a

    def ssm(self, camadas=(0, 2), H=3, junto=True, **troca):
        """Head 0: a = -ln2 and softplus(dt) = 1, half-life of 1 token. Head 1 keeps 1000 times more. Head 2 erases at once and the word has no weight in it."""
        g, p = np.random.default_rng(1), {}
        for c in camadas:
            w = g.normal(size=(H, 8))
            w[2:] = 0
            p[f'blk.{c}.ssm_a'] = -np.log(2) * np.array([1, .001, 500] + [500] * (H - 3))
            p[f'blk.{c}.ssm_dt.bias'] = np.full(H, np.log(np.e - 1))
            p[f'blk.{c}.ssm_beta_alpha.weight' if junto else f'blk.{c}.ssm_alpha.weight'] = np.concatenate([np.full((H, 8), 9.), w]) if junto else w
        return {**p, **troca}

    def sai(self, arq):
        with contextlib.redirect_stdout(io.StringIO()) as f:
            model_tabs._rm_mede(arq)
        return f.getvalue().strip().split('\n')[-1]

    def espera(self):
        t = time.time()
        while model_tabs.MT_JOB['retention_map']['rodando'] and time.time() - t < 5:
            time.sleep(.01)

    def recusa(self, fn, texto):
        with self.assertRaises(SystemExit) as e:
            fn()
        self.assertIn(texto, e.exception.msg)

    def test_meia_vida_e_o_numero_de_passos(self):
        for a, dt, alfa in ((-.03, .4, 0), (-.5, -2., 1.), (-.002, 1., -1.)):
            sobra, n, r = 1., 0, math.exp(a * math.log1p(math.exp(alfa + dt)))      # passo a passo, como o motor
            while sobra > .5:
                sobra, n = sobra * r, n + 1
            self.assertTrue(n - 1 <= model_tabs._rm_meia_vida(a, dt, alfa) <= n + 1e-9)

    def test_conta_com_alfa_junto_ou_sozinho(self):
        for junto, H in ((True, 3), (False, 5)):
            r = json.loads(self.sai(self.arquivo('m', self.ssm(H=H, junto=junto))))
            self.assertEqual((r['cabecas'], [x['l'] for x in r['camadas']], r['alfa']), (H, [0, 2], 'ssm_beta_alpha.weight' if junto else 'ssm_alpha.weight'))
            h = {x[0]: x for x in r['camadas'][0]['h']}
            self.assertAlmostEqual(h[0][1], 1, 3)
            self.assertAlmostEqual(h[1][1], 1000, 0)
            self.assertLess(h[0][2], h[0][1])                    # speeding up forgets sooner, slowing down keeps more
            self.assertGreater(h[0][3], h[0][1])
            self.assertEqual([x[0] for x in r['camadas'][0]['h']][-2:], [0, 1])            # from the one that forgets soonest to the one that keeps most
            self.assertLess(h[0][6], 9)                          # the row is alpha's, not beta's
            self.assertEqual(r['muito'], 2)

    def test_nao_guarda_nada_pede_as_duas_coisas(self):
        p = self.ssm()
        r = json.loads(self.sai(self.arquivo('m', p)))
        self.assertEqual(r['nada'], [[0, 2], [2, 2]])
        p['blk.0.ssm_beta_alpha.weight'][5] = 1                  # now the word weighs on its pace
        self.assertEqual(json.loads(self.sai(self.arquivo('m', p)))['nada'], [[2, 2]])

    def test_recusa_em_uma_frase(self):
        casos = (({'blk.0.attn_q.weight': np.ones((2, 2))}, 'não tem SSM'), (self.ssm(**{'blk.2.ssm_dt.bias': np.ones(4)}), 'SSM da camada 2 está num formato'),
                 (self.ssm(**{'blk.0.ssm_beta_alpha.weight': np.ones((3, 8))}), 'SSM da camada 0 está num formato'), (self.ssm(**{'blk.0.ssm_a': -np.ones((3, 16))}), 'num formato'),
                 (self.ssm(**{'blk.0.ssm_a': np.ones(3)}), 'não aceita'))
        for p, texto in casos:
            self.recusa(lambda: self.sai(self.arquivo('m', p)), texto)

    def test_mede_guarda_e_reabre(self):
        self.arquivo('b', self.ssm())
        self.arquivo('a-sem', {'blk.0.attn_q.weight': np.ones((2, 2))})
        r = model_tabs.retention_map_r_estado(None, {})
        self.assertEqual((r['modelos'], r['modelo'], r['marca'], r['res']), ([['b', ''], ['a-sem', 'Este modelo não tem SSM: não há rastro para medir.']], 'b', '', None))
        self.recusa(lambda: model_tabs.retention_map_r_medir(None, {'modelo': 'a-sem'}), 'não tem SSM')
        self.recusa(lambda: model_tabs.retention_map_r_medir(None, {'modelo': '../x'}), 'não está na lista')
        model_tabs.retention_map_r_medir(None, {'modelo': 'b'})
        self.espera()
        r = model_tabs.retention_map_r_estado(None, {})
        self.assertEqual((r['job']['erro'], r['res']['modelo'], r['res']['cabecas']), ('', 'b', 3))
        self.assertIsNone(model_tabs.retention_map_r_estado(None, {'tem': r['marca']})['res'])          # does not resend what the screen already has
        self.ms['b']['tam'] += 1                                 # the model file changed: the measurement is no longer valid
        self.assertEqual(model_tabs.retention_map_r_estado(None, {})['marca'], '')

    def test_uma_leitura_por_vez_e_so_o_dono(self):
        self.arquivo('b', self.ssm())
        self.recusa(lambda: model_tabs.retention_map_r_parar(None, {}), 'Nada em andamento')
        tabs.model_inspection_JOB['rodando'] = True
        self.recusa(lambda: model_tabs.retention_map_r_medir(None, {'modelo': 'b'}), 'Outra aba está lendo')
        tabs.model_inspection_JOB['rodando'] = False
        model_tabs.retention_map_ligar(self.srv)
        self.assertEqual(self.srv.SO_DONO, {'retention_map_medir', 'retention_map_parar'})
        self.assertEqual(self.srv.SEM_TRAVA, set(model_tabs.retention_map_rotas()))

    @unittest.skipUnless(sys.platform == 'linux', 'so no Linux')
    def test_no_processo_a_parte(self):
        self.assertEqual(json.loads(self.processo('retention_map', '_rm_mede', self.arquivo('b', self.ssm())))['cabecas'], 3)


class CamadasIrmas(unittest.TestCase):
    """The Twin layers tab with planted layers: finds the shuffled pairs, does not invent a pair where there is none, refuses in one sentence and stores."""

    def setUp(self):
        self.pasta, self.processo = tempfile.mkdtemp(), model_tabs._mt_processo
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.srv, self.ms = SimpleNamespace(SES={}, SEM_TRAVA=set(), SO_DONO=set()), {}
        for alvo, k, v in ((model_tabs, 'LT_PASTA', self.pasta + '/lt'), (model_tabs, 'layer_twins_SRV', self.srv), (tabs, '_insp_modelos', lambda: self.ms), (model_tabs, '_mt_processo', lambda f, fn, *a: self.sai(*a))):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        model_tabs.LT_FALTA.clear()
        model_tabs.MT_JOB['layer_twins'].update(rodando=False, erro='')
        tabs.model_inspection_JOB.update(rodando=False, parou=False, proc=None)

    def arquivo(self, nome, pecas):
        """pecas: {name: matrix}; F32 only."""
        s, cab, corpo = (lambda x: struct.pack('<Q', len(x)) + x.encode()), b'', b''
        for n, x in pecas.items():
            x = np.asarray(x, '<f4')
            cab += s(n) + struct.pack(f'<I{x.ndim}Q', x.ndim, *x.shape[::-1]) + struct.pack('<IQ', 0, len(corpo))
            corpo += x.tobytes() + bytes(-x.nbytes % 32)
        cab = b'GGUF' + struct.pack('<IQQ', 3, len(pecas), 0) + cab
        a = os.path.join(self.pasta, nome + '.gguf')
        open(a, 'wb').write(cab + bytes(-len(cab) % 32) + corpo)
        self.ms[nome] = {'id': a, 'nome': nome, 'gb': 0, 'tam': os.path.getsize(a)}
        return a

    def irmas(self, ne=24, d=160):
        """Layers 1 and 3: the same one, shuffled and with noise. Layer 4: unrelated. All added to a large common part, which must not count."""
        g = np.random.default_rng(6)
        x, self.ordem = g.normal(size=(ne, d)), g.permutation(ne)
        comum = 20 * g.normal(size=d)
        return {f'blk.{c}.ffn_gate_inp.weight': m + comum for c, m in ((1, x), (3, x[self.ordem] + .4 * g.normal(size=(ne, d))), (4, g.normal(size=(ne, d))))}

    def sai(self, arq):
        with contextlib.redirect_stdout(io.StringIO()) as f:
            model_tabs._lt_mede(arq)
        return f.getvalue().strip().split('\n')[-1]

    def espera(self):
        t = time.time()
        while model_tabs.MT_JOB['layer_twins']['rodando'] and time.time() - t < 5:
            time.sleep(.01)

    def recusa(self, fn, texto):
        with self.assertRaises(SystemExit) as e:
            fn()
        self.assertIn(texto, e.exception.msg)

    def test_acha_as_irmas_plantadas(self):
        r = json.loads(self.sai(self.arquivo('m', self.irmas())))
        self.assertEqual((r['camadas'], r['especialistas'], r['largura']), ([1, 3, 4], 24, 160))
        T = {(a, b): x for a, b, *x in r['tabela']}
        self.assertEqual(T[1, 3][0], 24)                         # all paired, and each with its own
        self.assertEqual({(int(self.ordem[j]), j) for j in range(24)}, {(a, b) for a, b, _ in r['pares']['1-3']})
        self.assertEqual(T[1, 3][2], int((self.ordem == np.arange(24)).sum()))
        self.assertAlmostEqual(T[1, 3][1], 1 / math.sqrt(1 + .4 ** 2), 1)
        self.assertLessEqual(max(T[1, 4][0], T[3, 4][0]), 2)     # unrelated: only chance
        self.assertLess(r['corte'], .5)
        c = [x[2] for x in r['pares']['1-3']]
        self.assertEqual(c, sorted(c, reverse=True))

    def test_mesma_conta_da_origem(self):
        a, b = (model_tabs._lt_centra(np.random.default_rng(k).normal(size=(30, 12))) for k in (1, 2))
        i, j, c, _ = model_tabs._lt_mutuos(a, b)
        M = a @ b.T
        self.assertEqual(list(zip(i, j)), [(x, y) for x in range(30) for y in range(30) if M[x, y] == M[x].max() == M[:, y].max()])
        np.testing.assert_allclose(c, M[i, j])
        self.assertTrue(np.isfinite(model_tabs._lt_centra(np.ones((3, 4)))).all())     # equal rows: zero is left, not an error

    def test_recusa_em_uma_frase(self):
        p, n = self.irmas(), 'blk.3.ffn_gate_inp.weight'
        for q, texto in (({'blk.0.attn_q.weight': np.ones((2, 2))}, 'não tem especialistas'), ({**p, n: np.ones((8, 160))}, 'num formato'), ({n: p[n]}, 'num formato'), ({**p, n: p[n] * np.nan}, 'números inválidos')):
            self.recusa(lambda: self.sai(self.arquivo('m', q)), texto)

    def test_mede_guarda_e_da_o_par(self):
        self.arquivo('b', self.irmas())
        self.arquivo('a-sem', {'blk.0.attn_q.weight': np.ones((2, 2))})
        r = model_tabs.layer_twins_r_estado(None, {})
        self.assertEqual((r['modelos'], r['modelo'], r['marca'], r['res']), ([['b', ''], ['a-sem', 'Este modelo não tem especialistas: não há o que parear.']], 'b', '', None))
        self.recusa(lambda: model_tabs.layer_twins_r_medir(None, {'modelo': 'a-sem'}), 'não tem especialistas')
        self.recusa(lambda: model_tabs.layer_twins_r_medir(None, {'modelo': '../x'}), 'não está na lista')
        self.recusa(lambda: model_tabs.layer_twins_r_par(None, {'modelo': 'b', 'a': '1', 'b': '3'}), 'não está medido')
        model_tabs.layer_twins_r_medir(None, {'modelo': 'b'})
        self.espera()
        r = model_tabs.layer_twins_r_estado(None, {})
        self.assertEqual((r['job']['erro'], r['res']['modelo'], 'pares' in r['res']), ('', 'b', False))
        self.assertIsNone(model_tabs.layer_twins_r_estado(None, {'tem': r['marca']})['res'])
        self.assertEqual(len(model_tabs.layer_twins_r_par(None, {'modelo': 'b', 'a': '1', 'b': '3'})['pares']), 24)
        self.recusa(lambda: model_tabs.layer_twins_r_par(None, {'modelo': '../x', 'a': '1', 'b': '3'}), 'não está medido')
        self.ms['b']['tam'] += 1                                 # the model file changed: the measurement is no longer valid
        self.assertEqual(model_tabs.layer_twins_r_estado(None, {})['marca'], '')

    def test_uma_leitura_por_vez_e_so_o_dono(self):
        self.arquivo('b', self.irmas())
        self.recusa(lambda: model_tabs.layer_twins_r_parar(None, {}), 'Nada em andamento')
        tabs.model_inspection_JOB['rodando'] = True
        self.recusa(lambda: model_tabs.layer_twins_r_medir(None, {'modelo': 'b'}), 'Outra aba está lendo')
        tabs.model_inspection_JOB['rodando'] = False
        model_tabs.layer_twins_ligar(self.srv)
        self.assertEqual(self.srv.SO_DONO, {'layer_twins_medir', 'layer_twins_parar'})
        self.assertEqual(self.srv.SEM_TRAVA, set(model_tabs.layer_twins_rotas()))

    @unittest.skipUnless(sys.platform == 'linux', 'so no Linux')
    def test_no_processo_a_parte(self):
        self.assertEqual(json.loads(self.processo('layer_twins', '_lt_mede', self.arquivo('b', self.irmas())))['especialistas'], 24)


class PalavrasEspecialistas(unittest.TestCase):
    """Words and experts, with a scan made here: 2 layers, 4 experts, 30 words and planted links."""

    def setUp(self):
        self.m, self.pasta = model_tabs, tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        os.makedirs(self.pasta + '/te')
        shutil.copy(os.path.join(self.m.TE_PASTA, 'route_index.py'), self.pasta + '/te')
        for k, v in (('moe_scanner_aba_PASTA', self.pasta + '/v'), ('TE_PASTA', self.pasta + '/te'), ('TE_NICE', [])):
            p = patch.object(self.m, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.m.TE_JOB.update(rodando=False, erro='', fim='')
        self.v = self.pasta + '/v/falso'
        self.varredura()

    def varredura(self, leitura=True):
        os.makedirs(self.v, exist_ok=True)
        rng = np.random.default_rng(1)

        def bloco(c, k, planta=()):
            d = {q: rng.integers(10, 30, (c, k, 4)).astype(np.int32) for q in ('pos', 'neg')}
            d.update(vpos=np.full((c, k, 4), .02, np.float32), vneg=np.full((c, k, 4), -.02, np.float32), media=np.zeros((c, k), np.float32), desvio=np.full((c, k), .01, np.float32))
            for e, i, q, t, z in planta:
                d[q][e, i, 0], d['v' + q][e, i, 0] = t, z * .01 * (1 if q == 'pos' else -1)
            return d
        for L in (3, 5):
            d = bloco(4, 2, [(2, 0, 'pos', 7, 30), (3, 1, 'neg', 7, 9)] if L == 5 else [(1, 1, 'pos', 7, 8)])
            np.savez(self.v + f'/lexico_{L:02d}.npz', ztopo=np.ones((4, 2)), **d)
            np.savez(self.v + f'/escrita_{L:02d}.npz', **{k: np.ones(4) for k in ('norma', 'estavel', 'efetivo')})
            if leitura:
                np.savez(self.v + f'/lexent_{L:02d}.npz', tem_chave=np.array(1), **{'e_' + k: v for k, v in bloco(4, 3, [(0, 0, 'pos', 8, 12), (0, 2, 'pos', 8, 9)] if L == 3 else []).items()},
                         **{'o_' + k: v for k, v in bloco(4, 3).items()})
        np.savez(self.v + '/lexico_controle.npz', z=np.full(50, 5.))
        if leitura:
            np.savez(self.v + '/lexent_controle.npz', e=np.full(50, 6.), o=np.full(50, 5.))
        pal = [f't{i}' for i in range(30)]
        pal[7:10] = [' medo', 'chave', '7']
        json.dump(pal, open(self.v + '/tokens.json', 'w'))
        json.dump({'camadas': [3, 5], 'caminhos': ['/m/Falso-Q8-00001-of-00002.gguf'], 'config': {'tokens': 4}, 'modelo': {}, 'tensores': {str(L): {'escrita': f'blk.{L}.ffn_down_exps.weight', 'comum': None} for L in (3, 5)}},
                  open(self.v + '/indice.json', 'w'))

    def monta(self):
        self.m.token_experts_r_montar(None, {'leitura': 'falso'})
        t = time.time()
        while self.m.TE_JOB['rodando'] and time.time() - t < 60:
            time.sleep(.02)
        self.assertEqual((self.m.TE_JOB['rodando'], self.m.TE_JOB['erro']), (False, ''))

    def pal(self, p):
        return self.m.token_experts_r_palavra(None, {'leitura': 'falso', 'palavra': p})

    def esp(self, c, e):
        return self.m.token_experts_r_especialista(None, {'leitura': 'falso', 'camada': c, 'esp': e})

    def recusa(self, fn, texto):
        with self.assertRaises(SystemExit) as e:
            fn()
        self.assertIn(texto, e.exception.msg)

    def test_a_palavra_acha_os_plantados_e_so_eles(self):
        self.monta()
        r = self.pal('medo')
        self.assertEqual([(x['camada'], x['esp'], x['forca'], x['acaso']) for x in r['write']['itens']], [(5, 2, 30, 5), (5, 3, 9, 5), (3, 1, 8, 5)])
        self.assertEqual((r['total'], r['write']['total'], r['write']['camadas'], r['read']['itens']), (3, 3, [(3, 1), (5, 2)], []))
        r = self.pal('chave')
        self.assertEqual([(x['camada'], x['esp'], x['forca'], x['por']) for x in r['read']['itens']], [(3, 0, 12, ['key', 'gate'])])

    def test_o_especialista_devolve_a_mesma_ligacao(self):
        self.monta()
        a = self.esp('5', '3')
        self.assertEqual(a['write'], [{'por': 'write', 'dir': 2, 'lados': [[], [[' medo', 9]]]}])
        b = self.esp(3, 0)['read']
        self.assertEqual([(x['por'], x['dir'], x['lados'][0]) for x in b], [('key', 1, [['chave', 12]]), ('gate', 2, [['chave', 9]])])
        self.assertEqual(self.esp(3, 'comum')['write'], [])

    def test_numeros_do_indice(self):
        self.monta()
        r = self.m.token_experts_r_estado(None, {})['leituras'][0]
        i = r['indice']
        self.assertEqual((r['nome'], r['aviso'], r['velho'], i['sentidos']['write'], i['palavras'], i['ligadas']), ('Falso-Q8', '', False, {'cortes': {'write_out': 5}, 'direcoes': 16, 'passam': 3}, 30, 2))
        self.assertEqual((i['sentidos']['read']['direcoes'], i['sentidos']['read']['passam'], i['pecas']['5'][0]), (48, 2, 'blk.5.ffn_down_exps.weight'))

    def test_sem_a_leitura_monta_e_avisa(self):
        shutil.rmtree(self.v)
        self.varredura(leitura=False)
        self.monta()
        self.assertIn('Falta a leitura', self.m.token_experts_r_estado(None, {})['leituras'][0]['aviso'])
        self.assertIsNone(self.pal('medo')['read'])
        self.assertEqual(self.pal('medo')['write']['total'], 3)

    def test_varredura_pela_metade_nao_monta(self):
        os.remove(self.v + '/lexico_05.npz')
        self.assertIn('em 1 das 2 camadas', self.m.token_experts_r_estado(None, {})['leituras'][0]['trava'])
        self.recusa(lambda: self.m.token_experts_r_montar(None, {'leitura': 'falso'}), 'Scanner MoE')
        self.recusa(lambda: self.pal('medo'), 'Monte o índice')

    def test_varredura_nova_deixa_o_indice_velho(self):
        self.monta()
        self.varredura()
        os.utime(self.v + '/lexico_03.npz', (1, 1))
        self.assertTrue(self.m.token_experts_r_estado(None, {})['leituras'][0]['velho'])

    def test_palavra_partida_e_numero(self):
        self.monta()
        r = self.pal('medroso')
        self.assertEqual((r['formas'], r['perto']), ([], [' medo']))                    # the longest common prefix: "med"
        self.assertEqual(self.pal('zebra')['perto'], [])
        self.assertEqual(self.pal('m%d')['perto'], [])                                # the % is a literal character, not a wildcard
        self.assertEqual(self.pal('7')['formas'], ['7'])                              # the word "7", not word number 7
        self.recusa(lambda: self.pal('  '), 'Escreva')

    def test_recusas(self):
        self.monta()
        self.recusa(lambda: self.esp('x', 1), 'números')
        self.recusa(lambda: self.esp(4, 1), 'camadas 3 a 5')
        self.recusa(lambda: self.esp(3, 4), '0 a 3')
        self.recusa(lambda: self.m.token_experts_r_palavra(None, {'leitura': '../v/falso', 'palavra': 'medo'}), 'Monte o índice')

    def test_parar_nao_guarda(self):
        faz = subprocess.Popen

        def lento(a, **k):
            return faz([sys.executable, '-c', 'import time; time.sleep(30)'], **k)
        with patch.object(self.m.subprocess, 'Popen', lento):
            self.m.token_experts_r_montar(None, {'leitura': 'falso'})
            t = time.time()
            while not self.m.TE_PROC['p'] and time.time() - t < 10:
                time.sleep(.01)
            self.recusa(lambda: self.m.token_experts_r_montar(None, {'leitura': 'falso'}), 'Já há')
            self.m.token_experts_r_parar(None, {})
            while self.m.TE_JOB['rodando'] and time.time() - t < 20:
                time.sleep(.01)
        self.assertIn('Parado', self.m.TE_JOB['erro'])
        self.assertIsNone(self.m.token_experts_r_estado(None, {})['leituras'][0]['indice'])

    def test_quem_pode(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        self.m.token_experts_ligar(s)
        self.assertEqual((s.SEM_TRAVA, s.SO_DONO), (set(self.m.token_experts_rotas()), {'token_experts_montar', 'token_experts_parar'}))


class EntradaPle(unittest.TestCase):
    """Extra input (PLE), in a small GGUF of the same shape made here: 3 tokens per row, 2 parts per group. The tab's math is compared with another one, written separately."""
    MULT, OFF, VOC, EOS = [3, 5, 7], [0, 50, 100, 150], [50, 50, 50, 50], 9

    def setUp(self):
        try:
            import gguf  # noqa: F401
        except ImportError:
            self.skipTest('a biblioteca gguf nao esta neste Python')
        self.m, self.pasta = model_tabs, tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        rng = np.random.default_rng(3)
        self.tab, self.val = self.q8(rng.normal(size=(200, 32))), self.q8(rng.normal(size=(64, 128)))
        arq = self.pasta + '/m.gguf'
        faz_gguf(arq, {'per_layer_token_embd.weight': ([32, 200], 'Q8_0', self.tab[0]), 'blk.1.ple_value.weight': ([128, 64], 'Q8_0', self.val[0]), 'blk.1.ple_key.weight': ([128, 128], 'Q8_0', self.q8(np.ones((128, 128)))[0])})
        self.ms = {n: {'id': arq, 'nome': n} for n in ('falso', 'sem', 'outra')}
        a = 'qwen4exp'
        ch = {'ple.layers': [1], 'ple.ngram_size': 3, 'ple.heads_per_ngram': 2, 'ple.eos_token_id': self.EOS, 'ple.layer_multipliers': self.MULT, 'ple.head_offsets': self.OFF, 'ple.head_vocab_sizes': self.VOC,
              'embedding_length_per_layer_input': 32, 'embedding_length': 64}
        chaves = lambda arch, d: {'chaves': [{'chave': 'general.architecture', 'valor': arch}] + [{'chave': f'{arch}.{k}', 'valor': v} for k, v in d.items()]}
        self.grava('falso', chaves(a, ch))
        self.grava('sem', chaves('qwen3', {}))
        self.grava('outra', chaves('deepseek9', {'ple.layers': [1]}))
        for o, k, v in ((self.m, 'PL_GUARDA', self.pasta + '/g'), (self.m, 'PL_NICE', []), (self.m, '_mt_modelos', lambda: (list(self.ms), 'falso')), (self.m.tabs, '_insp_modelos', lambda: self.ms),
                        (self.m.tabs, '_insp_pronto', lambda q: q['modelo']), (self.m.tabs, '_insp_arq', lambda n, p: f'{self.pasta}/{n}/{p}.json')):
            p = patch.object(o, k, v)
            p.start()
            self.addCleanup(p.stop)

    @staticmethod
    def q8(x):
        """(Q8_0 bytes, values they hold)"""
        b = x.reshape(-1, 32)
        s = (np.abs(b).max(1, keepdims=True) / 127).astype(np.float16)
        i = np.clip(np.round(b / s.astype(np.float32)), -127, 127).astype(np.int8)
        return b''.join(s[n].tobytes() + i[n].tobytes() for n in range(len(b))), (i * s.astype(np.float64)).reshape(x.shape)

    def grava(self, nome, card):
        os.makedirs(f'{self.pasta}/{nome}')
        pal = list('abcdeghiju') + ['Ġ', 'ab', 'Ġab']
        for n, d in (('card', card), ('vocabulary', [[i, p, p.replace('Ġ', ' ')] for i, p in enumerate(pal)]), ('merges', [[0, 0, 0, 0, 'a b'], [1, 0, 0, 0, 'Ġ ab']])):
            json.dump(d, open(f'{self.pasta}/{nome}/{n}.json', 'w', encoding='utf-8'))

    def le(self, texto, modelo='falso'):
        return self.m.ple_reader_r_ler(None, {'modelo': modelo, 'texto': texto})

    def erro(self, f):
        with self.assertRaises(SystemExit) as e:
            f()
        return e.exception.msg

    def conta(self, ids):
        """The same math, one token at a time, in Python integers."""
        out, antes = [], [-1, -1]
        for i in ids:
            linhas, mix, corta = [], i * self.MULT[0], False
            for s in (1, 2):
                a = antes[-s]
                corta = corta or a < 0 or a == self.EOS
                mix ^= (self.EOS if corta else a) * self.MULT[s]
                linhas += [mix % self.VOC[h] + self.OFF[h] for h in range(2 * s - 2, 2 * s)]
            partes = [self.val[1][:, 32 * k:32 * k + 32] @ self.tab[1][l] for k, l in enumerate(linhas)]
            v = sum(partes)
            out.append((linhas, float(np.linalg.norm(v)), [float(p @ v / (v @ v)) for p in partes]))
            antes.append(i)
        return out

    def test_entrega_igual_a_conta_a_parte(self):
        r = self.le('ab ab cab')
        ids = [t['id'] for t in r['tokens']]
        self.assertEqual([r['palavras'][str(i)] for i in ids], ['ab', ' ab', ' ', 'c', 'ab'])
        for t, (linhas, tam, fatias) in zip(r['tokens'], self.conta(ids)):
            self.assertEqual(t['linhas'], linhas)
            self.assertAlmostEqual(t['tamanho'], tam, 3)
            np.testing.assert_allclose(t['fatias'], fatias, atol=2e-4)
            self.assertAlmostEqual(sum(t['fatias']), 1, 3)
        self.assertEqual((r['tokens'][0]['antes'], r['tokens'][2]['antes'], r['camada'], r['grupos'], r['por_grupo'], r['linhas_da_tabela']), ([-1, -1], ids[:2], 1, [2, 3], 2, 200))
        self.assertEqual(len(r['sorteio']), 200)

    def test_a_ordem_das_palavras_muda_a_entrega(self):
        a, b = self.le('abe')['tokens'][-1], self.le('cde')['tokens'][-1]
        self.assertEqual(a['id'], b['id'])
        self.assertNotEqual(a['linhas'], b['linhas'])

    def test_guarda_a_ultima_e_os_sorteios(self):
        self.assertIsNone(self.m.ple_reader_r_estado(None, {})['res'])
        r = self.le('ab')
        self.assertEqual(self.m.ple_reader_r_estado(None, {'modelo': 'falso'})['res'], r)
        g = self.pasta + '/g/draws/falso.json'
        antes = os.stat(g).st_mtime_ns
        self.assertEqual(self.le('cab')['sorteio'], r['sorteio'])
        self.assertEqual(os.stat(g).st_mtime_ns, antes)

    def test_modelo_sem_a_peca_e_erros(self):
        e = lambda n: self.m.ple_reader_r_estado(None, {'modelo': n})
        self.assertEqual((e('falso')['porque'], e('sem')['porque']), ('', 'Este modelo não tem a entrada extra (PLE).'))
        self.assertIn('só foi conferida no Qwen4', e('outra')['porque'])
        self.assertIn('não tem', self.erro(lambda: self.le('ab', 'sem')))
        self.assertIn('Escreva', self.erro(lambda: self.le('  ')))
        self.assertIn('longo demais', self.erro(lambda: self.le('a' * 1001)))
        self.assertEqual(self.erro(lambda: self.le('c' * 81)), 'A frase tem 81 tokens. O limite é 80.')
        with self.m.PL_UMA:
            self.assertIn('em andamento', self.erro(lambda: self.le('ab')))

    def test_rotas(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        self.m.ple_reader_ligar(s)
        self.assertEqual((s.SEM_TRAVA, s.SO_DONO), ({'ple_reader_estado', 'ple_reader_ler'}, {'ple_reader_ler'}))


class TradutorPorCamada(unittest.TestCase):
    """The Layer translator tab with a toy model, whose answer is known, and a fake engine."""

    D, S, V = 24, 4, 60

    @classmethod
    def setUpClass(cls):
        """Final state = what the output reads. Layer 0 knows nothing, layer 1 knows only the text type, layer 2 has the answer in another language (a rotation) with noise."""
        import model_tabs
        cls.m, cls.r, cls.a = model_tabs, model_tabs._lt(), model_tabs._ah()
        D, S, V, n, g = cls.D, cls.S, cls.V, 900, np.random.default_rng(0)
        cls.out = cls.r.tr.Output(np.ones(S * D), g.normal(size=(6, S * D)) * .1, g.normal(size=(S * D, 6)) * .1, g.normal(size=(V, D)))
        doc = g.integers(0, 90, n)
        centro = g.normal(size=(3, D))[doc % 3]
        nucleo = centro + g.normal(size=(n, D)) * 1.2
        final = np.concatenate([nucleo * k for k in (1, .5, 2, 1.5)], 1) + g.normal(size=(n, S * D)) * .02
        giro = np.linalg.qr(g.normal(size=(S * D, S * D)))[0]
        cls.H = np.stack([g.normal(size=(n, S * D)), np.tile(centro, (1, S)) @ giro + g.normal(size=(n, S * D)) * .3, final @ giro + g.normal(size=(n, S * D)) * .3, final], 1).astype(np.float32)
        from layer_translator import texts
        cls.textos = [{'prompt': f'texto numero {i}', 'chat': i % 10 == 0, 'kind': ('code', 'prose', 'math')[d % 3], 'doc': f'd{d}', 'part': texts.part_of(f'd{d}')} for i, d in enumerate(doc)]
        cls.word = staticmethod(lambda i: f' p{int(i)}')

    def setUp(self):
        self.pasta = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.sessao, self.pedidos = None, []
        for alvo, k, v in ((self.r, 'OLD', self.pasta / 'velha'), (self.r, 'DATA', self.pasta / 'nova'), (self.r, 'output', lambda arq: (self.out, self.word)), (self.r, 'trouble', self.parou), (self.a, 'TAP', str(self.pasta / 'tap')),
                           (self.a, 'up', lambda passo: self.a.state.update(on=True, seq=0)), (self.a, 'down', lambda: self.a.state.update(on=False)), (self.a, 'alive', lambda: True), (self.r.engine.Engine, '_http', lambda e, rota, d: self.motor(e, rota, d)), (os, 'fsync', lambda f: None),
                           (self.r.collect, 'REST', 0), (self.r.collect, 'LONG', 0), (self.r.collect, 'run', self.sem_descanso(self.r.collect.run)), (self.m, '_dr_sessao', lambda: self.sessao)):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        for p in ('velha/blocks', 'tap'):
            (self.pasta / p).mkdir(parents=True)
        self.r._memo.clear()
        self.r.STOP.clear()
        self.a.state.update(on=False, seq=0)
        self.m.MT_JOB['layer_translator'].update(rodando=False, erro='', passo='')

    def sem_descanso(self, run):
        return lambda *p, **k: run(*p, rest=0, **k)

    def parou(self):
        if self.r.STOP.is_set():
            raise self.r.Stopped
        return ''

    def motor(self, e, rota, d):
        """Answers like the tap: state and status in a file, with the request's seq."""
        if rota == '/apply-template':
            return {'prompt': 'P: ' + d['messages'][0]['content']}
        self.pedidos.append(d['prompt'])
        i = int(d['prompt'].split()[-1]) if d['prompt'].split()[-1].isdigit() else 5
        h = self.H[i]
        (self.pasta / 'tap/capture.bin').write_bytes(self.r.engine.HEADER.pack(b'GUFOTAP\0', 1, 104, e.seq, 1, 1, 9, 0, 0, 9, 10, 5, len(h), h.shape[1], self.S, 0, -1, 0, 0, 0., 0) + h.tobytes() + bytes(h[0].nbytes))
        (self.pasta / 'tap/status').write_text(f'enabled 1\nseq {e.seq}\nerror \npasses_matched 1\n')
        return {'choices': [{'text': 'x', 'logprobs': {'tokens': [self.word(self.alvo(i))]}}]}

    def alvo(self, i):
        return self.out.words(self.out.mix(self.H[i:i + 1, -1]))[0, 0]

    def guarda(self, quantos=18, pasta='velha'):
        """textos and the first blocks, in the collection format."""
        (self.pasta / 'velha/texts.json').write_text(json.dumps(self.textos), encoding='utf-8')
        for n in range(quantos):
            i = np.arange(n * 50, n * 50 + 50)
            self.r.collect.store(self.pasta / pasta / 'blocks' / f'block_{n:03d}.npz', index=i, states=self.r.collect.half(self.H[i, :-1]), final=self.H[i, -1], words=np.array([self.word(self.alvo(k)) for k in i]))

    def treina(self):
        with contextlib.redirect_stdout(io.StringIO()) as s:
            self.r.train('modelo.gguf')
        return s.getvalue()

    def espera(self):
        t = time.time()
        while self.m.MT_JOB['layer_translator']['rodando'] and time.time() - t < 20:
            time.sleep(.01)
        return self.m.MT_JOB['layer_translator']

    def recusa(self, fn, q, texto):
        with self.assertRaises(SystemExit) as e:
            fn(None, q)
        self.assertIn(texto, e.exception.msg)

    def test_acha_a_resposta_noutra_lingua_e_nao_inventa(self):
        self.guarda()
        saida = self.treina()
        rep = self.r.cached(self.r.trained() / 'report.json')
        n = {x['layer']: x for x in rep['layers']}
        self.assertGreater(n[2]['translator'], .5)
        self.assertLess(n[2]['direct'], .15)
        self.assertEqual([n[l]['readable'] for l in range(4)], [False, False, True, True])      # layer 1 knows only the text type: it does not beat the fake translation
        self.assertEqual((rep['first_readable'], rep['complete'], n[3]['direct']), (2, True, 1))
        self.assertIn('passo 3 4', saida)

    def test_treino_continua_e_troca_so_quando_acaba(self):
        self.guarda(12)
        self.treina()
        velho = self.r.stamp()
        self.guarda(18)
        feitos, um = [], self.r.tr.one_layer

        def cai(*p):
            if len(feitos) == 2:
                raise KeyboardInterrupt
            feitos.append(p[-1])
            return um(*p)
        with patch.object(self.r.tr, 'one_layer', cai), self.assertRaises(KeyboardInterrupt):
            self.treina()
        self.assertEqual((feitos, self.r.stamp(), self.r.situation()['going']), ([0, 3], velho, 2))   # stopped midway: the previous complete training counts
        with patch.object(self.r.tr, 'one_layer', lambda *p: feitos.append(p[-1]) or um(*p)):
            self.treina()
        self.assertEqual((feitos, self.r.stamp(), len(list((self.r.DATA / 'translators').iterdir()))), ([0, 3, 2, 1], '900-4', 1))

    def test_le_um_vetor_do_npz_sem_abrir_o_resto(self):
        self.guarda(1)
        f = self.r.blocks()[0]
        with np.load(f) as z:
            for k in z.files:
                self.assertTrue(np.array_equal(self.r.member(f, k), z[k]), k)

    def test_coleta_so_o_que_falta_e_nao_grava_na_pasta_velha(self):
        self.guarda(16)
        antes, ditos = sorted((self.pasta / 'velha/blocks').iterdir()), []
        self.assertEqual(self.r.gather(self.a, lambda *p: ditos.append(p)), '')
        self.assertEqual((len(self.pedidos), self.pedidos[0], self.pedidos[1]), (100, 'P: texto numero 800', 'texto numero 801'))      # a question goes in the model's template, a text goes raw
        self.assertEqual(sorted((self.pasta / 'velha/blocks').iterdir()), antes)
        self.assertEqual([p.name for p in sorted((self.r.DATA / 'blocks').iterdir())], ['block_016.npz', 'block_017.npz'])
        d = np.load(self.r.blocks()[17])
        self.assertLess(np.abs(d['states'][3] - self.H[853, :-1]).max(), 5e-3)
        self.assertTrue(np.array_equal(d['final'], self.H[850:900, -1]))
        self.assertEqual((ditos[-1], self.a.state['on'], self.r.situation()['states']), (('reading', 17, 18, 50), False, 900))

    def test_parar_a_coleta_guarda_os_blocos_inteiros(self):
        self.guarda(15)
        self.r.situation()

        def diz(o, n, de, i=0):
            if (n, i) == (16, 5):
                self.r.STOP.set()
        self.assertRaises(self.r.Stopped, self.r.gather, self.a, diz)
        self.assertEqual((len(self.r.blocks()), self.a.state['on'], self.a.LOCK.locked()), (16, False, False))

    def test_le_a_frase_e_traduz(self):
        self.guarda()
        self.treina()
        i = self.r.read(self.a, 'texto numero 853', False, lambda *p: None)
        self.r.translate(i, 'modelo.gguf')
        x = self.m.layer_translator_r_abrir(None, {'id': i})
        self.assertEqual((x['said'], len(x['layers']), x['stamp'], x['words']), (self.word(self.alvo(853)), 4, self.r.stamp(), self.V))
        fim = x['layers'][3]
        self.assertEqual((fim['direct']['place'], fim['direct']['top'][0][0]), (1, x['said']))                     # the last layer, read directly, is the model itself
        z = self.out.mix(self.H[853:854, 3]) @ self.out.O.T
        self.assertAlmostEqual(fim['direct']['chance'], float((np.exp(z - z.max()) / np.exp(z - z.max()).sum()).max()), places=4)
        self.assertLessEqual(x['layers'][2]['translator']['place'], 5)
        self.assertEqual((self.r.same('texto numero 853', False), self.r.same('texto numero 853', True)), (i, None))
        self.assertEqual(x['known'], self.textos[853]['part'] != 'test')
        i = next(k for k, t in enumerate(self.textos) if t['part'] == 'test' and not t['chat'])
        for texto, sabe in ((self.textos[i]['prompt'], False), (next(t['prompt'] for t in self.textos if t['part'] == 'train' and not t['chat']), True)):      # a sentence from the training set: the screen warns that it was memorized
            k = self.r.read(self.a, texto, False, lambda *p: None)
            self.r.translate(k, 'modelo.gguf')
            self.assertEqual(self.r.cached(self.r.readings() / (k + '.json'))['known'], sabe)
        self.assertGreater(self.a.state['seq'], 0)                          # the Attention heads tab follows the count from here

    def test_mesma_frase_nao_liga_o_motor(self):
        self.guarda()
        self.treina()
        i = self.r.read(self.a, 'texto numero 7', False, lambda *p: None)
        self.r.translate(i, 'modelo.gguf')
        with patch.object(self.a, 'up', side_effect=AssertionError):
            self.assertEqual(self.m.layer_translator_r_ler(None, {'texto': ' texto numero 7 '}), {'ok': True, 'ja': i})

    def test_ler_segura_a_reserva_e_traduz_noutro_processo(self):
        self.guarda()
        self.treina()
        visto = []

        def roda(c, **k):
            visto.append((c[-2], pv.ocupado(), k['env']['OPENBLAS_NUM_THREADS']))
            return SimpleNamespace(returncode=0)
        with patch.object(self.m, 'subprocess', SimpleNamespace(run=roda)):
            self.m.layer_translator_r_ler(None, {'texto': 'texto numero 9'})
            j = self.espera()
        self.assertEqual((j['erro'], pv.ocupado(), visto[0][2]), ('', '', '6'))
        self.assertIn('Tradutor por camada', visto[0][1])
        self.assertTrue((self.r.readings() / (visto[0][0] + '.npz')).exists())

    def test_motor_ocupado_vira_recado(self):
        def up(passo):
            raise self.a.Refused('Outro teste está usando a placa de vídeo.')
        self.guarda(4)
        with patch.object(self.a, 'up', up):
            self.m.layer_translator_r_coletar(None, {})
            self.assertEqual(self.espera()['erro'], 'Outro teste está usando a placa de vídeo.')
        self.assertEqual((pv.ocupado(), self.a.LOCK.locked()), ('', False))

    def test_recusas(self):
        ler, coletar, treinar = self.m.layer_translator_r_ler, self.m.layer_translator_r_coletar, self.m.layer_translator_r_treinar
        self.recusa(ler, {'texto': 'oi'}, 'duas palavras')
        self.recusa(ler, {'texto': 'a ' * 900}, 'limite é 1600')
        self.recusa(ler, {'texto': 'uma frase'}, 'Ainda não há tradutores')
        self.recusa(treinar, {}, 'pelo menos 200')
        self.recusa(self.m.layer_translator_r_abrir, {'id': '../x'}, 'não existe')
        self.recusa(self.m.layer_translator_r_parar, {}, 'Nada em andamento')
        self.guarda(18)
        self.recusa(coletar, {}, 'já foram lidos')
        self.treina()
        self.recusa(treinar, {}, 'já usam todos')
        self.sessao = SimpleNamespace(est={'editados': {'blk.0.x': 1}}, modelo='x.gguf')
        self.recusa(ler, {'texto': 'uma frase'}, 'pesos editados')
        with patch.object(self.r, 'situation', lambda: {'texts': 900, 'blocks': 1, 'blocks_all': 117, 'free_gb': 5.}):
            self.recusa(coletar, {}, 'Falta espaço no disco: isto ocupa 3,9 GB e há 5 GB livres')

    def test_diz_quando_o_modelo_carregado_e_outro(self):
        estado = lambda: self.m.layer_translator_r_estado(None, {})['outro']
        self.assertEqual(estado(), '')
        self.sessao = SimpleNamespace(est={}, modelo='/m/Qwen3-4B-Q8_0.gguf')
        self.assertEqual(estado(), 'Qwen3-4B-Q8_0')
        self.sessao = SimpleNamespace(est={}, modelo=self.a.MODEL)
        self.assertEqual(estado(), '')

    def test_antes_do_treino_mostra_a_nota_que_ja_existe(self):
        velho = str(self.pasta) + '/primeiro.json'
        self.assertIsNone(self.m.layer_translator_r_estado(None, {})['prep']['report'])
        with open(velho, 'w') as f:
            json.dump({'layers': [{}] * 40, 'first_readable': 21, 'half_way': 33}, f)
        with patch.object(self.r, 'FIRST', __import__('pathlib').Path(velho)):
            p = self.m.layer_translator_r_estado(None, {})['prep']
        self.assertEqual((p['own_report'], p['report']['first_readable'], p['report']['half_way'], len(p['report']['layers'])), (False, 21, 33, 40))

    def test_parar_enquanto_liga(self):
        self.a.STOP.clear()
        self.m.MT_JOB['layer_translator'].update(rodando=True, tipo='ler', passo='lendo a frase')
        self.m.layer_translator_r_parar(None, {})
        self.assertFalse(self.a.STOP.is_set())
        self.m.MT_JOB['layer_translator'].update(passo='ligando o motor à parte: 3 s de cerca de 110')
        self.m.layer_translator_r_parar(None, {})
        self.assertTrue(self.a.STOP.is_set() and self.r.STOP.is_set())

    def test_so_o_dono_roda(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        self.m.layer_translator_ligar(s)
        self.assertEqual(s.SEM_TRAVA - s.SO_DONO, {'layer_translator_estado', 'layer_translator_abrir'})


class CriarCircuito(unittest.TestCase):
    """The Make a circuit tab with a fake model: the math is the same as the seven circuits, every run dies, who judges and who pushes."""

    def setUp(self):
        import model_tabs
        self.m, self.c, self.a = model_tabs, model_tabs._cm(), model_tabs._ah()
        self.pasta = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.sessao = SimpleNamespace(est={'editados': {}})
        for alvo, k, v in ((self.c, 'RUNS', os.path.join(self.pasta, 'runs')), (self.c, 'MINE', os.path.join(self.pasta, 'recipes.json')), (self.c, 'VECTORS', os.path.join(self.pasta, 'vectors')),
                           (self.c.cr, 'REST', 0), (self.m, '_dr_sessao', lambda: self.sessao), (self.m, 'CM_SRV', SimpleNamespace(_api=lambda: 'x'))):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.c.SNAP.clear()
        self.addCleanup(self.c.SNAP.clear)
        self.c.cr.STOP.clear()
        self.m.CM_JOB.update(rodando=False, erro='', passo='')

    def receita(self, nome='Garra'):
        return next(r for r in self.c.shipped() if r['name'] == nome)

    def vetores(self):
        rng, n = np.random.default_rng(0), self.c.FEELINGS
        fala = [f for f in n for _ in range(3)]
        X = rng.normal(size=(len(fala), 2, 64)).astype(np.float32)
        os.makedirs(self.pasta + '/estados')
        np.save(self.pasta + '/estados/states.npy', X)
        with open(self.pasta + '/estados/stories.json', 'w') as f:
            json.dump([{'feeling': x} for x in fala], f)
        self.assertEqual(self.c.fv.make(self.pasta + '/estados', self.c.VECTORS), 2)
        return X, fala

    def roda(self, textos, prova='answer', certa='7', nome='Garra', **k):
        """textos: the answer to each request, the last one repeats; or a function of the request."""
        c, pedidos = self.c, []
        fila = None if callable(textos) else list(textos)

        def write(pergunta, vetor=None):
            pedidos.append((pergunta, vetor))
            return (textos(pergunta) if fila is None else fila.pop(0) if len(fila) > 1 else fila[0]), True
        r = c.new(c.clean(self.receita(nome)), 'quanto é 3 + 4?', prova, certa, **k)
        c.advance(r, SimpleNamespace(write=write), lambda t: None, c.cr.STOP.is_set)
        return r, pedidos

    def recusa(self, fn, q, texto):
        with self.assertRaises(SystemExit) as e:
            fn(None, q)
        self.assertIn(texto, e.exception.msg)

    def espera(self):
        t = time.time()
        while self.m.CM_JOB['rodando'] and time.time() - t < 5:
            time.sleep(.01)

    def test_as_sete_sao_as_de_mixtures(self):
        c = self.c
        self.assertEqual(len(c.shipped()), 7)
        for r in c.shipped():
            veio, era = c.recipe(c.clean(r)), c.mx.RECIPES[r['name']]
            nomes = {**c.SAID[r['name']][0], era.adored: r['adored']}
            self.assertEqual((veio.pair, veio.feelings, veio.moves, veio.otherwise, veio.rework), (era.pair, era.feelings, era.moves, era.otherwise, era.rework))
            self.assertLessEqual(set(r['wrong']), {e['name'] for e in r['events']})
            rng = random.Random(r['name'])
            for _ in range(50):                                      # round by round, with random events, the same math
                a, b = c.mx.Mixture(veio), c.mx.Mixture(era)
                while b.alive():
                    self.assertEqual((a.levels(), a.move(), a.weights()), (b.levels(), b.move(), b.weights()))
                    e = rng.choice([*nomes, None])
                    a.feed({nomes[e]: 1} if e else {})
                    b.feed({e: 1} if e else {})
                self.assertFalse(a.alive())

    def test_duality_e_a_mesma_da_criatividade(self):
        le = lambda *p: open(os.path.join(os.path.dirname(os.path.abspath(self.m.__file__)), *p), encoding='utf-8').read().split()
        self.assertEqual(le('circuit_maker', 'duality.py'), le('creativity', 'duality.py'))

    def test_vida_por_conta(self):
        c = self.c
        for r in c.shipped():
            v = c.lives(c.clean(r))
            self.assertTrue(all(x['dies'] for x in v))
            self.assertLessEqual(v[0]['rounds'], v[2]['rounds'])
            for x in v:                                              # weakens, is never cut: does not lose more than half at once
                d = [l[r['drive']] for l in x['levels']]
                self.assertTrue(all(b >= a / 2 - 1e-3 for a, b in zip(d, d[1:])))
                self.assertLess(d[-1], c.duality.FLOOR)
        p = c.duality.life(lambda n: 0, drive=.8)
        self.assertEqual([round(l['hope'], 3) for l in c.lives(c.clean(self.receita()))[0]['levels'][:-1]], [x[0] for x in p])

    def test_sem_freio_nao_morre_e_e_recusada(self):
        r = self.receita()
        r.update(name='Minha', brake='', levels={'hope': .8, 'confidence': .3})
        j = self.m.circuit_maker_r_conta(None, {'receita': r})
        self.assertIn('não morre', j['erro'])
        self.assertEqual([v['dies'] for v in j['vidas']], [True, False, False])
        self.recusa(self.m.circuit_maker_r_guardar, {'receita': r}, 'não morre')
        self.recusa(self.m.circuit_maker_r_rodar, {'receita': r, 'pedido': 'abc', 'prova': 'person'}, 'não morre')
        r['brake'] = 'frustration'
        self.assertEqual(self.m.circuit_maker_r_conta(None, {'receita': r})['erro'], '')

    def test_receita_errada_diz_o_que_falta(self):
        for muda, diz in (({'drive': ''}, 'acelera'), ({'brake': 'hope'}, 'outro sentimento'), ({'levels': {'hope': .1}}, 'fraco demais'), ({'levels': {'hope': float('nan')}}, '0 a 100'), ({'levels': {'hope': .8, 'fome': 1}}, 'não foi captado'),
                          ({'events': [{'name': 'x', 'gives': {'frustration': 1}}]}, 'Nenhum acontecimento'), ({'adored': 'Avançou'}, 'mesmo nome'), ({'name': ' '}, 'nome')):
            self.assertIn(diz, self.m.circuit_maker_r_conta(None, {'receita': {**self.receita(), **muda}})['erro'])

    def test_guarda_reabre_e_apaga(self):
        self.recusa(self.m.circuit_maker_r_guardar, {'receita': self.receita()}, 'receita pronta')
        r = {**self.receita(), 'name': 'Minha'}
        self.m.circuit_maker_r_guardar(None, {'receita': r})
        self.m.circuit_maker_r_guardar(None, {'receita': {**r, 'goal': 'outro'}})
        self.assertEqual([(x['name'], x['goal']) for x in self.m.circuit_maker_r_receitas(None, {})['minhas']], [('Minha', 'outro')])
        self.m.circuit_maker_r_apagar(None, {'nome': 'Minha'})
        self.assertEqual(self.c.mine(), [])

    def test_resposta_certa_acha_retrabalha_e_entrega(self):
        r, pedidos = self.roda(['tentei\nRESPOSTA: 5', 'de novo\n**RESPOSTA: 5**', 'RESPOSTA: 7'])
        t = r['arms'][0]['tries']
        self.assertEqual([x['event'] for x in t[:3]], ['falhou de um jeito novo', 'falhou do mesmo jeito', 'a solução foi conferida'])
        self.assertTrue(len(t) > 3 and all(x['rework'] and x['fed'] == {} for x in t[3:]))        # the finding does not cut: the strength that is left goes to it
        self.assertTrue(all(x['move'] == r['recipe']['rework'] for x in t[3:]))
        self.assertTrue(r['arms'][0]['final']['ok'] and r['status'] == 'done')
        self.assertIn('tentativa 3', pedidos[-1][0])
        self.assertTrue(all(v is None for _, v in pedidos))
        self.assertEqual(json.load(open(os.path.join(self.c.RUNS, r['id'] + '.json'), encoding='utf-8'))['status'], 'done')

    def test_o_sentimento_mais_forte_manda(self):
        r, pedidos = self.roda(['RESPOSTA: 5'])
        t = r['arms'][0]['tries']
        self.assertEqual([x['lead'] for x in t], ['', '', '', 'frustration'])                      # on the fourth, frustration exceeded hope
        self.assertIn('Agora: largar o método inteiro', pedidos[3][0])

    def test_nunca_acha_morre_e_diz_o_que_faltou(self):
        r, pedidos = self.roda(['não sei'])
        a = r['arms'][0]
        self.assertEqual(len(a['tries']), self.c.lives(r['recipe'])[0]['rounds'])                 # an answer without the line does not feed it
        self.assertIn(r['recipe']['gives_up'], pedidos[-1][0])
        self.assertFalse(a['final']['ok'])

    def test_sempre_morre_no_pior_caso(self):
        rng = random.Random(4)
        for r in self.c.shipped():
            for _ in range(20):
                opcoes = ['', *(e['name'] for e in r['events'])]
                with patch.object(self.c, 'keep', lambda x: None), patch.object(self.c, 'judge', lambda run, arm, ask: self.c.feed(run, arm, rng.choice(opcoes)) or True):
                    n = self.c.new(self.c.clean(r), 'pedido', 'person')
                    self.c.advance(n, SimpleNamespace(write=lambda *a: ('x', True)), lambda t: None, lambda: False)
                self.assertLessEqual(len(n['arms'][0]['tries']), self.c.duality.longest())
                self.assertTrue(n['arms'][0]['final'])

    def test_o_modelo_julga_noutro_contexto(self):
        def fala(p):
            return ('Está bom.\nESCOLHA: 1' if 'BOM' in p.split('Trabalho a conferir:')[1] else 'Falta.\nESCOLHA: 4') if 'ESCOLHA' in p else 'BOM' if 'Tentativa 1' in p else 'ruim'
        r, pedidos = self.roda(fala, 'model', '')
        t = r['arms'][0]['tries']
        self.assertEqual([x['event'] for x in t[:2]], ['avançou', 'a solução foi conferida'])
        self.assertEqual(t[0]['why'], 'Falta.')
        self.assertNotIn('Tentativas já feitas', next(p for p, _ in pedidos if 'ESCOLHA' in p))
        self.assertEqual(self.c.picked(r, 'nao sei')[0], None)
        self.assertEqual(self.c.picked(r, 'x\n**ESCOLHA: 0**')[0], '')
        self.assertEqual(self.c.picked(r, 'ESCOLHA: 9')[0], None)

    def test_pessoa_julga_sem_segurar_a_reserva(self):
        m, c, feitos = self.m, self.c, []

        @contextlib.contextmanager
        def door(run, api, a, say):
            yield SimpleNamespace(write=lambda q, v=None: (feitos.append((q, pv.ocupado())), ('texto', True))[1])
        with patch.object(c, 'door', door):
            i = m.circuit_maker_r_rodar(None, {'receita': self.receita(), 'pedido': 'um problema', 'prova': 'person'})['id']
            self.espera()
            self.assertEqual((pv.ocupado(), len(feitos)), ('', 1))
            self.assertIn('Criar circuito', feitos[0][1])
            e = m.circuit_maker_r_estado(None, {'id': i})
            self.assertEqual((e['rodada']['status'], e['rodada']['arms'][0]['tries'][0]['fed']), ('waiting', None))
            self.assertIsNone(m.circuit_maker_r_estado(None, {'id': i, 'tem': e['marca']})['rodada'])      # nothing changed: does not send again
            self.recusa(m.circuit_maker_r_julgar, {'id': i, 'acontecimento': 'inventado'}, 'não é da receita')
            c.SNAP.clear()                                           # the panel restarted: the run comes back from the file
            m.circuit_maker_r_julgar(None, {'id': i, 'acontecimento': 'avançou'})
            self.espera()
            r = m.circuit_maker_r_estado(None, {'id': i})['rodada']
            self.assertEqual((r['status'], len(r['arms'][0]['tries']), r['arms'][0]['tries'][1]['levels']['hope']), ('waiting', 2, 1.0))
            m.circuit_maker_r_julgar(None, {'id': i, 'acontecimento': r['recipe']['adored']})
            self.espera()                                            # after the finding it reworks on its own and delivers
            self.assertEqual(m.circuit_maker_r_estado(None, {'id': i})['rodada']['status'], 'done')
            self.recusa(m.circuit_maker_r_julgar, {'id': i, 'acontecimento': ''}, 'não está esperando')

    def test_parar_e_continuar(self):
        c = self.c

        def write(q, v=None):
            c.cr.STOP.set()
            return 'RESPOSTA: 5', True
        r = c.new(c.clean(self.receita()), 'pedido', 'answer', '7')
        with self.assertRaises(c.cr.Stopped):
            c.advance(r, SimpleNamespace(write=write), lambda t: None, c.cr.STOP.is_set)
        r = c.every()[0]
        self.assertEqual((r['status'], len(r['arms'][0]['tries'])), ('stopped', 1))
        c.advance(r, SimpleNamespace(write=lambda q, v=None: ('RESPOSTA: 7', True)), lambda t: None, lambda: False)
        self.assertEqual([x['event'] for x in r['arms'][0]['tries']][:2], ['falhou de um jeito novo', 'a solução foi conferida'])
        self.a.STOP.clear()
        self.m.circuit_maker_r_parar(None, {})
        self.assertFalse(self.a.STOP.is_set())                       # when not running, does not touch the other tab

    def test_vetores_sao_centro_menos_media(self):
        X, fala = self.vetores()
        d, tam = self.c.fv.load(self.c.VECTORS, 1)
        for f in ('doubt', 'calm'):
            quer = X[[i for i, x in enumerate(fala) if x == f], 1].mean(0) - X[:, 1].mean(0)
            self.assertLess(np.abs(d[f] - quer).max(), 1e-5)
        self.assertAlmostEqual(tam, float(np.linalg.norm(X[:, 1], axis=1).mean()), 4)
        self.assertEqual(self.c.fv.layers(self.c.VECTORS), [0, 1])

    def test_comparar_empurrao_e_sorteado_tem_a_mesma_forca(self):
        self.vetores()
        r, pedidos = self.roda(['RESPOSTA: 5'], layer=1, force=.2, compare=True)
        self.assertEqual([a['kind'] for a in r['arms']], ['plain', 'circuit', 'push', 'random'])
        self.assertTrue(all(a['final'] for a in r['arms']) and not r['arms'][0]['tries'])
        self.assertEqual(r['engine'], 'aside')
        d, tam = self.c.fv.load(self.c.VECTORS, 1)
        vs = [v for _, v in pedidos if v is not None]
        n = len(r['arms'][2]['tries'])
        self.assertEqual((len(vs), n), (2 * n, len(r['arms'][3]['tries'])))
        c = self.c.mx.Mixture(self.c.recipe(r['recipe']))
        for i, t in enumerate(r['arms'][2]['tries']):                # the vector is the one from mixtures.blend, with the strength the accelerator has now
            self.assertTrue(np.array_equal(vs[i], self.c.mx.blend(c, d, .2 * tam)))
            self.assertAlmostEqual(float(np.linalg.norm(vs[i])), .2 * tam * c.pair.drive, 4)
            self.assertTrue(np.allclose(np.sort(np.abs(vs[i])), np.sort(np.abs(vs[n + i]))))      # random: the same numbers, in other places
            self.assertLess(abs(float(vs[i] @ vs[n + i])) / float(vs[i] @ vs[i]), .6)
            c.feed(t['fed'])
        self.assertIsNone(pedidos[0][1])
        self.assertIsNone(pedidos[-1][1])                            # the delivery comes out without a push

    def test_quem_julga_nao_sabe_qual_e(self):
        self.vetores()
        ordens = {tuple(a['kind'] for a in self.c.new(self.c.clean(self.receita()), 'abc', 'person', layer=1, force=.2, compare=True, when=1e9 + i)['arms']) for i in range(30)}
        self.assertGreater(len(ordens), 3)
        self.assertEqual({o[0] for o in ordens}, {'plain'})

    def test_o_empurrao_entra_na_camada_e_some(self):
        feito, pasta = [], self.pasta

        class Motor:
            TAP, state = pasta, {'used': 0}

            def control(self, **k):
                feito.append((k['op'], k.get('layer'), round(float(np.abs(np.fromfile(os.path.join(pasta, 'inject.bin'), '<f4')).max()), 3) if k['op'] == 'add' else 0))

            def post(self, rota, d):
                return {'prompt': 'P'} if rota == '/apply-template' else {'choices': [{'text': 'x', 'finish_reason': 'length' if d['max_tokens'] < 100 else 'stop'}]}
        p = self.c.Pushed(Motor(), 13)
        self.assertEqual(p.write('q', np.float32([0, 2, -1])), ('xxxxx', True))
        self.assertEqual([x for x in feito if x[0] == 'add'], [('add', 13, v) for v in (2, 1.5, 1, .5)])
        self.assertEqual(p.a.state['used'] > 0, True)
        feito.clear()
        p.write('q')
        self.assertEqual({x[0] for x in feito}, {'off'})

    def test_corretor_e_recusas(self):
        c, m, g = self.c, self.m, self.receita()
        self.assertEqual([c.kind_of(x)[1] for x in ('-12', '3/4/2020', '7:30', 'São Paulo | Sampa')], ['int', 'data', 'hora', 'texto'])
        self.recusa(m.circuit_maker_r_rodar, {'receita': g, 'pedido': 'abc', 'prova': 'answer', 'certa': '3,5'}, 'número inteiro')
        self.recusa(m.circuit_maker_r_rodar, {'receita': g, 'pedido': '', 'prova': 'person'}, 'Escreva o pedido')
        self.recusa(m.circuit_maker_r_rodar, {'receita': g, 'pedido': 'abc', 'prova': 'person', 'empurrao': True, 'camada': 1, 'forca': .2}, 'Gere os vetores')
        self.vetores()
        self.sessao.est['editados'] = {'blk.0.x': 1}
        self.recusa(m.circuit_maker_r_rodar, {'receita': g, 'pedido': 'abc', 'prova': 'person', 'empurrao': True, 'camada': 1, 'forca': .2}, 'pesos editados')
        self.sessao = None
        self.recusa(m.circuit_maker_r_rodar, {'receita': g, 'pedido': 'abc', 'prova': 'person'}, 'Nenhum modelo')
        self.assertEqual((c.every(), m.CM_JOB['rodando']), ([], False))


class MapaDeAssuntos(unittest.TestCase):
    """The Subjects tab without a model: the reading, the map math in a case where the answer is known, and which model each map belongs to."""
    TEXTO = '\n'.join(f'{a}: um {a}, dois {a}, três {a}, quatro {a}' for a in ('Culinária', 'Direito', 'Música', 'Futebol', 'Carros'))

    def setUp(self):
        import model_tabs
        self.m, self.pasta = model_tabs, tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        if self.m.SM_PASTA not in sys.path:
            sys.path.insert(0, self.m.SM_PASTA)
        import subject_build, subject_scan
        self.b, self.r = subject_build, subject_scan
        self.s = SimpleNamespace(modelo='/m/Modelo-Q8-00001-of-00002.gguf', motor='gufo', est={'editados': {}},
                                 tensores={f'blk.{c}.ffn_gate_inp.weight': {'dims': [16, 32]} for c in range(1, 4)} | {'blk.0.attn.weight': {'dims': [4, 4]}})
        for k, v in (('SM_MAPAS', self.pasta + '/mapas'), ('SM_VELHOS', self.pasta + '/velhos'), ('_dr_sessao', lambda: self.s)):
            p = patch.object(self.m, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.m.SM_GUARDA.clear()
        self.m.SM_PARA.clear()
        self.m.SM_JOB.update(rodando=False, erro='', passo='', pct=0)

    def plano(self, assuntos=5, temas=4):
        nomes = [f'A{i}' for i in range(assuntos)]
        return {'model': 'M', 'when': 'hoje', 'layers': 4, 'experts': 32, 'tokens': 8, 'subjects': nomes,
                'texts': [[a, f'{a} {t} {m}'] for a in nomes for t in range(temas) for m in range(3)], 'themes': [i for i in range(assuntos * temas) for _ in range(3)]}

    def lido(self, plano, planta, semente=0):
        """planta: {subject: [(layer, expert)]} always used in it; the rest is a random draw equal for all."""
        rng, sai = np.random.default_rng(semente), {}
        for i, (a, _) in enumerate(plano['texts']):
            u = {(c, int(e)): 1 for c in range(1, 4) for e in rng.choice(np.arange(10, 32), 6, False)}
            u.update({k: 8 for k in planta.get(a, [])})
            sai[i] = {'i': i, 'n': 8, 'seen': [0, 8, 8, 8], 'used': [[*k, v] for k, v in sorted(u.items())], 'said': ''}
        return sai

    def test_acha_exatamente_o_que_foi_plantado(self):
        planta = {'A0': [(1, 0), (2, 1)], 'A1': [(3, 2)], 'A2': [(1, 3), (1, 4), (3, 5)]}
        p = self.plano()
        d = self.b.build(p, self.lido(p, planta), seconds=.1, draws=40)
        achou = {}
        for _x, _y, a, c, e, dentro, fora, _s in d['cel']:
            achou.setdefault(f'A{a}', []).append((c, e))
            self.assertEqual((dentro, fora), (100, 0))
        self.assertEqual({k: sorted(v) for k, v in achou.items()}, planta)
        self.assertEqual((d['cap'], d['achados'], d['basta'], d['prof'][2], len(set(map(tuple, (c[:2] for c in d['cel']))))), ([2, 1, 3, 0, 0], 6, True, [0, 2, 0, 1], 6))
        self.assertLessEqual(d['acaso'], .1)

    def test_parentesco_vem_do_que_e_repartido_e_nao_da_camada_que_ninguem_leu(self):
        planta = {f'A{i}': [(1, i - 1), (2, i - 1)] for i in range(2, 9)} | {'A0': [(1, 0), (2, 0), (3, 2)], 'A1': [(1, 0), (2, 0), (3, 3)]}
        for semente in range(3):
            p = self.plano(9)
            s = self.b.build(p, self.lido(p, planta, semente), seconds=.05, draws=5)['sim']      # layer 0 was never read
            self.assertGreater(s[0][1], 25)
            self.assertLess(max(s[a][b] for a in range(9) for b in range(9) if {a, b} != {0, 1}), 12)

    def test_sem_assunto_nenhum_o_mapa_sai_vazio(self):
        p = self.plano()
        d = self.b.build(p, self.lido(p, {}), seconds=.1, draws=40)
        self.assertEqual((d['cel'], d['basta'], sum(d['cap'])), ([], False, 0))

    def test_o_sorteio_troca_temas_inteiros(self):
        """Three texts on the same topic are not three pieces of evidence: they move together in the random draw."""
        dono, tema = np.repeat([0, 1, 2], 6), np.repeat(range(6), 3)
        for k in range(5):
            d = self.b.drawn(dono, tema, np.random.default_rng(k))
            self.assertTrue(all(len(set(d[tema == t])) == 1 for t in range(6)) and sorted(d) == sorted(dono))

    def test_camada_que_nao_foi_lida_fica_fora_da_conta(self):
        p, l = self.plano(), None
        l = self.lido(p, {'A0': [(1, 0)]})
        for i in range(12, 18):                                 # in A1 texts layer 1 failed: does not count as "did not use"
            l[i]['seen'] = [0, 2, 8, 8]
        shown, valid, dono = self.b.table(p, l)
        t, r = self.b.rates(shown, valid, dono, 5)
        self.assertEqual((int(valid[:, 1].sum()), float(t[0, 1, 0]), float(r[0, 1, 0])), (54, 1., 0.))

    def test_leitura_para_e_continua(self):
        pedidos = []

        class Leitor:
            C = 2

            def token(self, corpo):
                pedidos.append(corpo['prompt'])
                n = len(corpo['prompt']) - len('P:x0')
                return {'content': 'a', 'stopped_eos': n >= 2}, None, (None if n == 1 else [[[3, .5], [4, .5]], []]), []
        post = lambda rota, c: {'prompt': 'P:' + c['messages'][0]['content']}
        plano = {'tokens': 5, 'texts': [['A', 'x0'], ['B', 'x1']]}
        arq = self.pasta + '/l.jsonl'
        self.r.run(Leitor(), post, plano, arq, say=lambda *a, **k: None, rest=0)
        d = self.r.done(arq)
        self.assertEqual((sorted(d), d[0]['n'], d[0]['seen'], d[0]['used']), ([0, 1], 2, [2, 0], [[0, 3, 2], [0, 4, 2]]))        # the middle one was not read; the last one counts
        with open(arq, 'r+', encoding='utf-8') as f:            # the power went out in the middle of the second line
            t = f.read()
            f.seek(0)
            f.truncate()
            f.write(t[:len(t) - 20])
        pedidos.clear()
        self.r.run(Leitor(), post, plano, arq, say=lambda *a, **k: None, rest=0)
        self.assertEqual((sorted(self.r.done(arq)), {x[:4] for x in pedidos}), ([0, 1], {'P:x1'}))

    def espera(self):
        for _ in range(1500):
            if not self.m.SM_JOB['rodando']:
                return
            time.sleep(.02)
        self.fail('nao terminou')

    def medir(self, **q):
        return self.m.subject_map_r_medir(None, {'lista': self.TEXTO, **q})

    def processo(self, arq, *a):
        """In place of the engine reading, a ready-made one; the map is the real one."""
        if arq == 'subject_scan.py':
            with open(a[0], encoding='utf-8') as f:
                p = json.load(f)
            self.planos = getattr(self, 'planos', []) + [p]
            with open(a[1], 'w', encoding='utf-8') as f:
                f.writelines(json.dumps(x) + '\n' for x in self.lido(dict(p, layers=4), {'Direito': [(2, 0)]}).values())
            for l in [json.loads(x) for x in open(a[1], encoding='utf-8')][:1]:
                self.assertEqual(l['i'], 0)
        else:
            with open(a[0], encoding='utf-8') as f, patch.object(self.b, 'SECONDS', .1):
                d = self.b.build(dict(json.load(f), tokens=8), self.r.done(a[1]), seconds=.1, draws=20)
            with open(a[2], 'w', encoding='utf-8') as f:
                json.dump(d, f)

    def test_mede_o_carregado_e_o_rotulo_e_so_dele(self):
        with patch.object(self.m, '_sm_roda_processo', self.processo):
            self.medir()
            self.espera()
        self.assertEqual(self.m.SM_JOB['erro'], '')
        p = self.planos[0]
        self.assertEqual((p['model'], p['layers'], p['experts'], len(p['texts']), p['themes'][:4]), ('Modelo-Q8', 4, 32, 60, [0, 0, 0, 1]))
        e = self.m.subject_map_r_estado(None, {})
        self.assertEqual((list(e['mapas']), e['carregado'], e['nao'], e['falta']), (['Modelo-Q8'], 'Modelo-Q8', '', None))
        self.assertEqual(self.m.subject_map_r_ler(None, {'modelo': 'Modelo-Q8'})['mapa']['modelo'], 'Modelo-Q8')
        self.s.modelo = '/m/Outro.gguf'                         # model changed: no label from the previous one
        self.assertIsNone(self.m._sm_plano('Modelo-Q8'))        # the next measurement starts from zero

    def test_parada_guarda_e_outra_lista_recomeca(self):
        def para(arq, plano, lido, *_):
            with open(lido, 'a', encoding='utf-8') as f:
                f.write('{"i": 0}\n')
            self.m.pv.fim('Parado.')
        with patch.object(self.m, '_sm_roda_processo', para):
            self.medir()
            self.espera()
            e = self.m.subject_map_r_estado(None, {})
            self.assertEqual((e['falta'], e['lista']), ([1, 60], self.TEXTO))
            self.medir()
            self.espera()
            self.assertEqual(self.m.subject_map_r_estado(None, {})['falta'], [2, 60])
            self.medir(lista=self.TEXTO + '\nModa: a, b, c')
            self.espera()
            self.assertEqual(self.m.subject_map_r_estado(None, {})['falta'], [1, 69])

    def test_recusas(self):
        def nao(trecho, **q):
            with self.assertRaises(SystemExit) as e:
                self.medir(**q)
            self.assertIn(trecho, e.exception.msg)
        nao('3 temas ou mais', lista='A: um, dois')
        nao('de 4 a 40 assuntos', lista='A: um, dois, três')
        nao('até 30 letras', lista='A' * 31 + ': um, dois, três')
        self.s.est['editados'] = {'x': ['escala']}
        nao('pesos editados')
        self.s.est['editados'] = {}
        self.s.motor = 'llama'
        nao('no gufo')
        self.s.tensores = {'blk.0.attn.weight': {'dims': [4, 4]}}
        nao('não tem especialistas')
        with self.assertRaises(SystemExit):
            self.m.subject_map_r_ler(None, {'modelo': '../../x'})

    def test_quem_pode_mandar(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        self.m.subject_map_ligar(s)
        self.assertEqual((s.SO_DONO, s.SEM_TRAVA), ({'subject_map_medir', 'subject_map_parar'}, set(self.m.subject_map_rotas())))


class EfeitoPorModelo(Metodos):
    """Which tensor types the engine obeys, per model: measures, puts back, stores for the right model and does not borrow from another."""

    def setUp(self):
        super().setUp()
        self.s.motor = 'gufo'
        for k, v in (('FE_PASTA', self.pasta + '/fe'), ('_dr_sessao', lambda: self.s), ('diff_repair_SRV', srv), ('_fe_perguntas', lambda: [{'p': p, 'certa': []} for p in 'abcd'])):
            p = patch.object(self.m, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.m.FE_GUARDA.clear()
        self.m.FE_JOB.update(rodando=False, passo='', pct=0, erro='', fim='')
        self.regra = {'a': lambda ed: False, 'b': lambda ed: any('attn_output' in n for n in ed), 'c': lambda ed: False, 'd': lambda ed: False}

    def mede(self):
        self.m.family_effect_r_iniciar(None, {})
        self.espera()
        return self.m.family_effect_r_estado(None, {})

    def test_mede_um_de_cada_tipo_e_devolve(self):
        j = self.mede()
        self.assertEqual((j['job']['erro'], {k: v['efeito'] for k, v in j['tabela'].items()}), ('', {'attn_output.weight': True, 'ssm_out.weight': False}))
        self.assertEqual((j['tabela']['ssm_out.weight']['tensor'], j['tabela']['ssm_out.weight']['como']), ('blk.4.ssm_out.weight', 'bytes de blk.0.ssm_out.weight'))
        self.limpo()
        self.assertIs(srv.EFEITO.get('ssm_out.weight'), False)                       # the Weight editor and the other tabs read from here
        self.assertIsNone(srv.EFEITO.get('nunca_visto.weight'))

    def test_a_medida_de_um_modelo_nao_vale_para_outro(self):
        os.makedirs(self.pasta + '/fe/old')
        self.poe(self.pasta + '/fe/old/Outro-Modelo.json', {'ssm_out.weight': {'efeito': False}})
        self.assertEqual(self.m._fe_tabela(), {})
        self.poe(self.pasta + f'/fe/old/{self.m._fe_nome(self.s)}.json', {'ssm_out.weight': {'efeito': False}})
        self.assertEqual(self.m._fe_tabela(), {'ssm_out.weight': False})

    def test_antes_de_ligar_as_abas_nada_e_escondido(self):
        with patch.object(self.m, 'diff_repair_SRV', None), patch.object(self.m, 'method_tools_SRV', None):
            self.assertIsNone(srv.EFEITO.get('ple_key.weight'))

    def test_parar_devolve_e_nao_troca_a_tabela(self):
        def regra(ed):
            if ed:
                self.m.MT_PARA.set()
            return False
        self.regra['a'] = regra
        self.assertRegex(self.mede()['job']['erro'], r'Parado: \d de 2 tipos')
        self.assertEqual(self.m._fe_tabela(), {})
        self.limpo()

    def test_sem_irma_inverte_o_sinal_e_a_lista_de_evitar_vale(self):
        for c in range(1, self.N):
            del self.s.ende[f'blk.{c}.ssm_out.weight']
        self.poe(self.m.MT_EVITAR, {'blk.4.attn_output.weight': 'cai'})
        pecas = dict((f, (n, i)) for f, n, i in self.m._fe_pecas(self.s))
        self.assertEqual(pecas['ssm_out.weight'], ('blk.0.ssm_out.weight', None))
        self.assertNotIn('blk.4.attn_output.weight', pecas['attn_output.weight'])
        self.assertEqual(self.mede()['tabela']['ssm_out.weight']['como'], 'sinal invertido')
        self.limpo()

    def test_o_original_que_varia_nao_mede(self):
        z = iter(range(99))
        self.regra = {p: (lambda ed: f'x{next(z)}') for p in 'abcd'}
        self.assertIn('respondeu diferente', self.mede()['job']['erro'])

    def test_uma_pergunta_passa_do_que_o_indexador_precisa(self):
        self.doCleanups()
        ps = self.m._fe_perguntas()
        self.assertEqual(len(ps), 5)
        self.assertGreater(len(re.findall(r'\w+|[^\w\s]', ps[-1]['p'])), 1600)          # each word has one piece or more: goes over 2,052
        self.assertIn('caixa 137 guarda', ps[-1]['p'].split('\n')[136])


class FerramentasDeEdicao(Metodos):
    """Strength, failure case, interaction and restore per layer, without a model. The last one's fake engine adds up the layers and speaks the breakpoint protocol."""
    def setUp(self):
        super().setUp()
        for f in self.m.ET_NOMES:
            self.m.MT_RES[f] = {}
            self.m.MT_JOB[f].update(rodando=False, passo='', pct=0, erro='', fim='')

    def erro(self, f):
        return self.m.MT_JOB[f]['erro']

    # ---- intensidade
    def forca(self, n):
        """How much of the edit (0 -> 10 in the first number of an F32 tensor) is in memory."""
        t, e = self.s.tensores[n], self.s.ende[n]
        x = np.frombuffer(bytes(self.s.mem.b[e:e + 4]), '<f4')[0]
        d = np.frombuffer(self.s.disco[t['pos']:t['pos'] + 4], '<f4')[0]
        return float((x - d) / (10 - d))

    def dose(self, regra, **k):
        self.n = self.nome(2, 'ssm_out')
        self.salva('e', {self.n: {(0, 0): 10.}})
        self.regra = {x: (lambda ed, f=f: f(self.forca(self.n))) for x, f in regra.items()}
        q = {'edicao': 'salva:e', 'doses': '0,25 0,5 1 1,5', 'alvo': 'a1 | ouro\na2 | ouro', 'controle': 'c1 | ouro\nc2 | ouro'}
        R = self.roda('edit_dose', {**q, **k})
        self.assertEqual(self.erro('edit_dose'), '')
        self.limpo()
        return R

    BOA = {'a1': lambda f: f > .4, 'a2': lambda f: f > .4, 'c1': lambda f: f < 1.2, 'c2': lambda f: f < 1.2}

    def test_dose_escolhe_a_menor_e_confirma(self):
        R = self.dose(self.BOA)
        v = R['veredito']
        self.assertEqual((v['escolhida'], v['frase'], [len(d['ganhou']) for d in v['doses']], [len(d['perdeu']) for d in v['doses']]), (.5, 'confirmada', [0, 1, 1, 1], [0, 0, 0, 1]))
        self.assertEqual((R['bytes_fora'], sorted(R['doses'][0]['r'])), (0, ['0', '2']))                       # the search never sees the held-out ones
        json.dumps(R)

    def test_dose_que_so_serve_na_busca_nao_confirma(self):
        self.assertEqual(self.dose({**self.BOA, 'a2': lambda f: f > .9})['veredito']['frase'], 'nao confirmou')

    def test_dose_perda_acima_do_limite_reprova(self):
        ruim = {**self.BOA, 'c1': lambda f: f < .3}
        v = self.dose(ruim)
        self.assertEqual((v['veredito']['escolhida'], v['veredito']['frase']), (None, 'nenhuma'))
        self.assertNotIn('reserva', v)

    def test_dose_perda_dentro_do_limite_passa(self):
        self.assertEqual(self.dose({**self.BOA, 'c1': lambda f: f < .3}, perdas=1)['veredito']['escolhida'], .5)

    def test_dose_sem_alvo_para_antes_de_escrever(self):
        R = self.dose({**self.BOA, 'a1': lambda f: True})
        self.assertEqual((R['veredito']['frase'], R['doses']), ('sem alvo', []))

    def test_dose_um_e_a_edicao_e_a_escala_e_linear(self):
        n, rng = self.nome(1, 'ssm_out'), np.random.default_rng(2)
        for n in (self.nome(1, 'ssm_out'), self.nome(1)):
            t = self.s.tensores[n]
            d = pv.amostra_disco(t, 0, t['bytes'])
            x = pv.para_numeros(t['tipo'], d)
            novo = pv.para_bytes(t['tipo'], (x + rng.standard_normal(x.shape) * .1).astype('f4'), x, d)
            self.assertEqual(self.m._ed_dose(t, d, novo, 1), novo)
            y, m = pv.para_numeros(t['tipo'], novo), pv.para_numeros(t['tipo'], self.m._ed_dose(t, d, novo, .5))
            self.assertLess(float(np.abs(m - (x + y) / 2).max()), .02)

    def test_dose_recusas(self):
        ok = {'edicao': 'salva:e', 'doses': '0,5 1', 'alvo': 'a | x\nb | x', 'controle': 'c | x\nd | x'}
        for q, t in (({'doses': '1'}, '2 a 8'), ({'doses': '0 1'}, 'maiores que 0'), ({'doses': 'x 1'}, 'separadas'), ({'alvo': 'a | x'}, 'ao menos duas'), ({'controle': 'a | x\nd | x'}, 'duas listas'), ({'meta': 0.5}, 'meta'), ({}, 'edição guardada')):
            self.recusa(lambda: self.m.edit_dose_r_iniciar(None, {**ok, **q}), t)
        self.assertEqual(self.m._ed_doses('0,25, 0.5; 1'), [.25, .5, 1])

    # ---- interacao
    def test_margem(self):
        t = [(' Paris', -.5), ('Ly', -1.), (' ', -2.), ('Par', -3.)]
        self.assertEqual((self.m._mt_margem(t, ['Paris']), self.m._mt_margem(t, ['Roma']), self.m._mt_margem(t, ['Lyon'])), (.5, None, -.5))

    def test_interacao_do_par(self):
        a, b = self.nome(1), self.nome(2)
        self.regra = {'pa': lambda ed: a in ed, 'pb': lambda ed: b in ed}
        soma = {frozenset(): -4., frozenset({a}): 1., frozenset({b}): -3., frozenset({a, b}): 5.}

        def pedir(texto, n):
            ed = {x for x in self.s.ende if self.mexida(x)}
            return ('ouro' if self.regra[texto](ed) else 'chumbo'), [('x', 0., [('ouro', soma[frozenset(ed)]), ('chumbo', 0.)])]
        self.salva('a', {a: {(0, 0): 3.}})
        self.salva('b', {b: {(0, 0): 3.}})
        with patch.object(tabs.measurements, 'pedir', pedir):
            R = self.roda('edit_pair', {'a': 'salva:a', 'b': 'salva:b', 'pa': 'pa | ouro', 'pb': 'pb | ouro'})
        self.assertEqual([(x['i'], x['AB_i']) for x in R['veredito']['interacao']], [(0, 3.), (1, 3.)])              # 5 - 1 + 3 - 4
        self.limpo()

    # ---- failure case
    def caso(self, falha, n=12, prompt='', **k):
        """n edits, one per tensor; falha(active edits, prompt) says whether the answer comes out wrong."""
        ns = [self.nome(c, f) for c in range(self.N) for f in ('attn_output', 'ssm_out')][:n]
        for i, x in enumerate(ns):
            self.salva(f'e{i:02}', {x: {(0, 0): 3.}})
        self.pedidos = []

        def pedir(texto, _):
            ed = {i for i, x in enumerate(ns) if self.mexida(x)}
            self.pedidos.append(texto)
            r = 'chumbo' if falha(ed, texto) else 'ouro'
            return r, [(r, 0., [(r, 0.)])]
        with patch.object(tabs.measurements, 'pedir', pedir):
            R = self.roda('edit_bisect', {'tipo': 'caso', 'edicoes': [f'salva:e{i:02}' for i in range(n)], 'prompt': prompt, 'falha': 'chumbo', 'limite': 120, **k})
        self.assertEqual(self.erro('edit_bisect'), '')
        self.limpo()
        return R
    PROMPT = 'Leia o texto. Ele fala de barcos.\nO capitao guardou a chave azul no cofre. Choveu muito.\nResponda: onde esta a chave?'

    def test_caso_duas_de_doze_edicoes_e_o_prompt_curto(self):
        R = self.caso(lambda ed, p: {3, 9} <= ed and 'chave azul' in p and 'onde' in p, prompt=self.PROMPT)
        self.assertEqual((R['frase'], R['achou'], R['minimo_edicoes'], R['minimo_prompt'], R['original_falha'], R['original_curto']), ('reduzido', [3, 9], True, True, False, False))
        self.assertEqual(R['curto'].split(), ['chave', 'azul', 'onde'])

    def test_caso_que_nao_vem_das_edicoes(self):
        R = self.caso(lambda ed, p: 'chave' in p, n=3, prompt=self.PROMPT)
        self.assertEqual((R['original_falha'], R['achou'], R['curto'].strip()), (True, [], 'chave'))

    def test_caso_sem_edicoes_so_prompt(self):
        R = self.caso(lambda ed, p: 'cofre' in p, n=0, prompt=self.PROMPT)
        self.assertEqual((R['frase'], R['curto'].strip()), ('reduzido', 'cofre.'))

    def test_caso_curto_que_falha_tambem_sem_edicao_avisa(self):
        R = self.caso(lambda ed, p: 'azul' in p and (0 in ed or 'capitao' not in p), n=2, prompt=self.PROMPT)
        self.assertTrue(R['original_curto'] and not R['original_falha'])

    def test_caso_que_nao_falha_ou_e_instavel(self):
        self.assertEqual(self.caso(lambda ed, p: False, n=2, prompt='x y')['frase'], 'nao falha')
        vez = []
        self.assertEqual(self.caso(lambda ed, p: vez.append(1) or len(vez) == 1, n=2, prompt='x y')['frase'], 'instavel')

    def test_caso_limite_nao_promete_minimo(self):
        R = self.caso(lambda ed, p: {3, 9} <= ed and 'azul' in p, prompt=self.PROMPT, limite=5)
        self.assertEqual((R['frase'], R['minimo_edicoes'], R['minimo_prompt']), ('reduzido', False, False))
        self.assertLessEqual(sum(p['papel'] in ('edicoes', 'prompt') for p in R['passos']), 5)

    def test_cortes_remontam_o_prompt(self):
        for t in (self.PROMPT, 'a', '\n\n x.  y!\n', '1.5 ok? sim;  nao\tfim'):
            for _, p in self.m.CR_CORTES:
                self.assertEqual(''.join(self.m._cr_corta(t, p)), t)

    def test_caso_recusas(self):
        for q, t in (({'prompt': ''}, 'prompt'), ({'prompt': 'p'}, 'palavra'), ({'prompt': 'p', 'falha': 'x', 'limite': 3}, '5 a 120'), ({'prompt': 'p', 'falha': 'x', 'edicoes': ['salva:nada']}, 'edição guardada')):
            self.recusa(lambda: self.m.edit_bisect_r_iniciar(None, {'tipo': 'caso', **q}), t)

    # ---- restore per layer
    C, D = 8, 16

    def liga_motor(self, no_fim=0., passadas=1, mtp=False, eco=0.):
        """h[c] = h[c-1] + w[c]; w[c] changes when the tensor of layer c was touched. Margin = h[C-1][0] - 5 * no_fim."""
        d = self.pasta + '/tap'
        os.makedirs(d, exist_ok=True)
        open(d + '/status', 'w').write('seq 0\nerror \n')
        self.motor = {'pid': int(self.s.pid), 'porta': 9, 'pasta': d, 'camadas': self.C, 'fluxos': 4, 'dim': self.D, 'reduzido': False, 'mtp': mtp}
        num, kv, m = [0], tabs._dep_kv, self.m

        def grava(a, b):
            with open(d + '/' + a + '.t', 'wb') as g:
                g.write(b if isinstance(b, bytes) else b.encode())
            for _ in range(2000):                               # on Windows the replace fails while the other side is reading the file
                try:
                    return os.replace(d + '/' + a + '.t', d + '/' + a)
                except PermissionError:
                    time.sleep(.001)
            raise OSError('arquivo preso: ' + a)

        def avisa(tipo, motivo, c, passada):
            num[0] += 1
            grava('event', f'id {num[0]}\nkind {tipo}\nreason {motivo}\nerror \nlayer {c}\npass {passada}\ntime_ms 1\n'.encode())

        def pedir(texto, n):
            alvo = kv(d + '/control').get('stop')
            for passada in range(passadas):
                H, h = np.zeros((self.C, self.D), 'f4'), np.zeros(self.D, 'f4')
                for c in range(self.C):
                    w = np.full(self.D, .5, 'f4')
                    if self.mexida(self.nome(c)):
                        w -= 2
                    h = h + w
                    H[c] = h
                    motivo = 'breakpoint'
                    while alvo == str(c):
                        grava('stop.bin', b'\0' * struct.calcsize(tabs.DEP_CAB) + H.tobytes())
                        avisa('stop', motivo, c, passada)
                        q, t0 = {}, time.time()
                        while q.get('id') != str(num[0]) or 'do' not in q:
                            q = kv(d + '/command')
                            if time.time() - t0 > 10:
                                raise OSError('sem comando')
                            time.sleep(.001)
                        if q['do'] != 'edit':
                            avisa('run', q['do'], c, passada)
                            break
                        novo, f = np.fromfile(d + '/inject.bin', '<f4'), int(q.get('streams', 15))
                        for k in range(4):
                            if f >> k & 1:
                                h[k * 4:k * 4 + 4] = novo[k * 4:k * 4 + 4]
                        h = h + np.float32(eco)
                        H[c], motivo = h, 'edited'
            z = float(h[0]) - no_fim * any(self.mexida(self.nome(c)) for c in range(self.C))
            t = [('Paris', z), ('Roma', 0.)]
            return max(t, key=lambda x: x[1])[0], [(max(t, key=lambda x: x[1])[0], 0., t)]
        dbg = types.SimpleNamespace(DEPURANDO=False, sandbox=types.SimpleNamespace(PORTA_MODELO=8091, fechar=lambda x: self.fechou.append(x)))
        self.fechou, self.dbg = [], dbg
        for p in (patch.object(tabs.measurements, 'pedir', pedir), patch.object(tabs, '_dep_motor', lambda: self.motor), patch.object(tabs, 'debugger_SRV', dbg), patch.object(tabs, '_dep_grava', grava), patch.dict(tabs.DEP_X, motor=self.motor, seq=0)):
            p.start()
            self.addCleanup(p.stop)

    def repor(self, camadas, **k):
        self.liga_motor(**k)
        self.salva('e', {self.nome(c): {(0, 0): 3.} for c in camadas})
        R = self.roda('layer_restore', {'edicao': 'salva:e', 'pergunta': 'p'})
        self.limpo()
        self.assertNotIn('stop', open(self.motor['pasta'] + '/control').read())
        return R

    def test_repor_acha_as_camadas_que_mudam(self):
        R = self.repor((2, 5, 6))
        v = R['veredito']
        self.assertEqual((self.erro('layer_restore'), R['frase'], R['certa'], R['errada']), ('', 'achou', 'Paris', 'Roma'))
        self.assertEqual([round(x, 2) for x in v['ganho']], [0, 0, .33, 0, 0, .33, .33, 0])
        self.assertEqual((set(v['ordem'][:3]), round(v['volta'][-1], 3), round(v['nada'], 3), len(v['sorteio']), R['bytes_fora']), ({2, 5, 6}, 1., 0., 3, 0))
        self.assertEqual([round(x, 2) for x in v['fluxos']['2']], [.33, 0, 0, 0])                                 # the margin reads only the first stream
        json.dumps(R)

    def test_repor_efeito_depois_das_camadas(self):
        R = self.repor((3,), no_fim=8.)
        self.assertEqual(R['frase'], 'depois')

    def test_repor_mesma_palavra(self):
        with patch.object(self.m, '_ed_dose', None):
            R = self.repor((0,))
        self.assertEqual((R['frase'], R['camadas']), ('mesma palavra', []))

    def test_repor_estado_que_nao_pega_e_recusado(self):
        R = self.repor((2, 5, 6), eco=.5)
        self.assertIn('não é o que o motor devolveu', self.erro('layer_restore'))
        self.assertEqual(R['camadas'], [])

    def test_repor_pergunta_em_duas_leituras_e_recusada(self):
        self.repor((2, 5, 6), passadas=2)
        self.assertIn('longa demais', self.erro('layer_restore'))

    def test_repor_fecha_e_abre_a_porta_do_principal(self):
        self.liga_motor()
        self.motor['porta'] = 8091
        self.salva('e', {self.nome(c): {(0, 0): 3.} for c in (2, 5, 6)})
        self.roda('layer_restore', {'edicao': 'salva:e', 'pergunta': 'p'})
        self.assertEqual((len(self.fechou), self.dbg.DEPURANDO, self.erro('layer_restore')), (1, False, ''))

    def test_repor_recusa_motor_errado(self):
        self.liga_motor(mtp=True)
        q = {'edicao': 'salva:e', 'pergunta': 'p'}
        self.recusa(lambda: self.m.layer_restore_r_iniciar(None, q), 'MTP')
        self.salva('e', {self.nome(1): {(0, 0): 3.}})
        self.motor.update(mtp=False, pid=-5)
        self.recusa(lambda: self.m.layer_restore_r_iniciar(None, q), 'não é o do modelo')
        with patch.object(tabs, '_dep_motor', lambda: None):
            self.recusa(lambda: self.m.layer_restore_r_iniciar(None, q), 'parada por camada')


GRUPOS['pulse_kl'] = ({'PulsoKL': PulsoKL}, dict(warnings='ignore'))
GRUPOS['model_inspection'] = ({'Inspecao': Inspecao}, dict(warnings='ignore'))
GRUPOS['visuals'] = ({'Visuais': Visuais}, dict(warnings='ignore'))
GRUPOS['word_cloud'] = ({'PalavrasNaNuvem': PalavrasNaNuvem}, dict(warnings='ignore'))
GRUPOS['pulse_cloud'] = ({'PulsoNaNuvem': PulsoNaNuvem}, dict(warnings='ignore'))
GRUPOS['method_tools'] = ({'Metodos': Metodos}, dict(warnings='ignore'))
GRUPOS['fix_answer'] = ({'Corrigir': Corrigir}, dict(warnings='ignore'))
GRUPOS['damage_map'] = ({'MapaDeEstrago': MapaDeEstrago}, dict(warnings='ignore'))
GRUPOS['diff_repair'] = ({'CompararReparar': CompararReparar}, dict(warnings='ignore'))
GRUPOS['part_cards'] = ({'FichasDasPecas': FichasDasPecas}, dict(warnings='ignore'))
GRUPOS['attention_heads'] = ({'CabecasDeAtencao': CabecasDeAtencao}, dict(warnings='ignore'))
GRUPOS['creativity'] = ({'AbaCriatividade': AbaCriatividade}, dict(warnings='ignore'))
GRUPOS['model_manual'] = ({'ManualDoModelo': ManualDoModelo}, dict(warnings='ignore'))
GRUPOS['retention_map'] = ({'MapaDoRastro': MapaDoRastro}, dict(warnings='ignore'))
GRUPOS['layer_twins'] = ({'CamadasIrmas': CamadasIrmas}, dict(warnings='ignore'))
GRUPOS['token_experts'] = ({'PalavrasEspecialistas': PalavrasEspecialistas}, dict(warnings='ignore'))
GRUPOS['ple_reader'] = ({'EntradaPle': EntradaPle}, dict(warnings='ignore'))
GRUPOS['layer_translator'] = ({'TradutorPorCamada': TradutorPorCamada}, dict(warnings='ignore'))
GRUPOS['circuit_maker'] = ({'CriarCircuito': CriarCircuito}, dict(warnings='ignore'))
GRUPOS['subject_map'] = ({'MapaDeAssuntos': MapaDeAssuntos}, dict(warnings='ignore'))
GRUPOS['family_effect'] = ({'EfeitoPorModelo': EfeitoPorModelo}, dict(warnings='ignore'))
GRUPOS['edit_tools'] = ({'FerramentasDeEdicao': FerramentasDeEdicao}, dict(warnings='ignore'))


def _faz_gguf(caminho, tensores, alin=32):
    """A real GGUF v3, small: {name: (dims, type, bytes)}."""
    tx = lambda s: struct.pack('<Q', len(s)) + s.encode()
    cab, dados = b'GGUF' + struct.pack('<IQQ', 3, len(tensores), 1) + tx('general.name') + struct.pack('<I', 8) + tx('fake'), b''
    for n, (dims, tipo, b) in tensores.items():
        cab += tx(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', pv.NUM_TIPO[tipo], len(dados))
        dados += b + bytes(-len(b) % alin)
    with open(caminho, 'wb') as f:
        f.write(cab + bytes(-len(cab) % alin) + dados)


class Exportar(teste_unificacao_Base):
    """The edit goes to the right place in the file and no other byte changes. A model in three parts, with real GGUF files."""
    A, B, C = 'blk.0.attn_output.weight', 'blk.1.ssm_out.weight', 'blk.2.attn_output.weight'

    def setUp(self):
        super().setUp()
        rng, s = np.random.default_rng(8), self.s
        self.orig = os.path.join(self.pasta, 'orig')
        os.makedirs(self.orig)
        q8 = np.zeros(48, pv.Q8)
        q8['d'], q8['q'] = .01, rng.integers(-127, 128, (48, 32))
        f32 = lambda n: rng.standard_normal(n).astype('<f4').tobytes()
        partes = [{self.A: ([128, 12], 'Q8_0', q8.tobytes()), 'blk.0.x.weight': ([7], 'F32', f32(7))},
                  {'blk.1.y.weight': ([33], 'F32', f32(33)), self.B: ([32, 12], 'F32', f32(384)), 'blk.1.z.weight': ([5], 'F32', f32(5))}, {self.C: ([32, 12], 'F32', f32(384))}]
        self.arqs = [os.path.join(self.orig, f'mod-0000{i}-of-00003.gguf') for i in (1, 2, 3)]
        s.tensores, s.ende, mem = {}, {}, b''
        for a, p in zip(self.arqs, partes):
            _faz_gguf(a, p)
            for n, t in pv.ler_gguf(a).items():
                s.tensores[n], s.ende[n] = t, len(mem)
                mem += pv.amostra_disco(t, 0, t['bytes'])
        s.modelo, s.mem.b[:] = self.arqs[0], mem
        s.est.update(ende=s.ende, editados={}, posse={}, modelo=s.modelo)
        self.antes = [Path(a).read_bytes() for a in self.arqs]
        self.copias = os.path.join(self.pasta, 'copias')
        for p in (patch.object(srv, 'COPIAS', self.copias), patch.object(srv, 'EXP_FOLGA', 0), patch.object(srv, 'EDICOES', self.pasta + '/edicoes'),
                  patch.object(pv, 'arquivos_do_modelo', lambda pid, m: list(self.arqs)), patch.object(model_tabs, 'method_tools_SRV', srv)):
            p.start()
            self.addCleanup(p.stop)

    def edita(self, t, v=2):
        srv.executa('op', {'t': t, 'op': 'escala', 'v': v, 'alcance': 'tensor'})

    def vai(self, modo, nome=''):
        srv.executa('exportar', {'modo': modo, 'nome': nome})
        for _ in range(2000):
            if not srv.EXP_JOB['rodando']:
                return srv.EXP_JOB
            time.sleep(.005)
        self.fail('the export did not finish')

    def certo(self, arqs):
        """Each tensor in the file == memory, and every byte outside the tensors == original."""
        for a, velho in zip(arqs, self.antes):
            b = bytearray(Path(a).read_bytes())
            self.assertEqual(len(b), len(velho))
            for n, t in pv.ler_gguf(a).items():
                self.assertEqual(bytes(b[t['pos']:t['pos'] + t['bytes']]), self.s.mem.ler(self.s.ende[n], t['bytes']), n)
                b[t['pos']:t['pos'] + t['bytes']] = velho[t['pos']:t['pos'] + t['bytes']]
            self.assertEqual(bytes(b), velho)

    def da_copia(self, nome):
        return [os.path.join(self.copias, nome, f'{nome}-0000{i}-of-00003.gguf') for i in (1, 2, 3)]

    def intacto(self):
        self.assertEqual([Path(a).read_bytes() for a in self.arqs], self.antes)

    def test_new_copy(self):
        self.edita(self.A)
        self.edita(self.B)
        j = self.vai('nova', 'my copy')
        self.assertEqual((j['erro'], j['feito']['tensores'], j['feito']['arquivo']), ('', 2, self.da_copia('my-copy')[0]))
        self.certo(self.da_copia('my-copy'))
        self.intacto()
        self.assertEqual(set(self.s.est['editados']), {self.A, self.B})
        self.assertEqual(os.listdir(self.copias), ['my-copy'])
        self.assertIn('already a copy', self.vai('nova', 'my copy')['erro'])

    def test_update_writes_only_what_changed(self):
        self.edita(self.A)
        self.vai('nova', 'c')
        inodes = [os.stat(a).st_ino for a in self.da_copia('c')]
        srv.executa('restaurar', {'t': self.A})
        self.edita(self.C, 3)
        self.assertEqual(self.vai('copia', 'c')['erro'], '')
        self.certo(self.da_copia('c'))
        self.intacto()
        self.assertEqual(inodes, [os.stat(a).st_ino for a in self.da_copia('c')])
        f = self.le(os.path.join(self.copias, 'c', srv.EXP_FICHA))
        self.assertEqual((f['tensores'], 'incompleta' in f), ([self.C], False))

    def test_update_refuses_another_layout(self):
        self.edita(self.A)
        self.vai('nova', 'c')
        ruim = self.da_copia('c')[1]
        with open(ruim, 'ab') as f:
            f.write(b'x')
        antes = [Path(a).read_bytes() for a in self.da_copia('c')]
        self.edita(self.B)
        self.assertIn('same layout', self.vai('copia', 'c')['erro'])
        self.assertEqual(antes, [Path(a).read_bytes() for a in self.da_copia('c')])

    def test_into_the_model_and_back(self):
        srv.executa('por', {'t': self.B, 'coluna': 1, 'linha': 1, 'bloco': 0, 'valor': 9})
        srv.executa('salvar', {'nome': 'old'})
        srv.executa('restaurar', {'t': 'tudo'})
        self.edita(self.B)
        self.edita(self.C)
        j = self.vai('modelo')
        self.assertEqual(j['erro'], '')
        self.certo(self.arqs)
        self.assertEqual((self.s.est['editados'], srv.HIST), ({}, []))
        self.recusa(lambda: srv.executa('carregar', {'nome': 'old'}), 'no longer fits')
        srv.executa('carregar', {'nome': j['feito']['volta']})                        # the memory goes back to the original
        self.assertEqual(self.vai('modelo')['erro'], '')                              # and so does the file
        self.intacto()
        srv.executa('carregar', {'nome': 'old'})                                    # with the file back, the old edit fits again

    def test_failure_midway_puts_the_file_back(self):
        self.edita(self.A)
        self.edita(self.C)
        de_verdade, vez = pv.exportar_tensor, []

        def quebra(s, n, f):
            vez.append(n)
            if len(vez) == 2:
                f.seek(s.tensores[n]['pos'])
                f.write(b'junk')
                raise OSError('disk')
            return de_verdade(s, n, f)
        with patch.object(pv, 'exportar_tensor', quebra):
            self.assertIn('disk', self.vai('modelo')['erro'])
        self.intacto()
        self.assertEqual((set(self.s.est['editados']), srv._exp_le(self.pasta + '/edicoes/written.json', []), glob.glob(self.pasta + '/edicoes/*.pvz')), ({self.A, self.C}, [], []))

    def test_read_only_refuses_and_leaves_no_trace(self):
        self.edita(self.A)
        with patch.object(srv, '_exp_gravavel', lambda a: None):
            self.assertIn('read-only', self.vai('modelo')['erro'])
        self.intacto()
        self.assertFalse(os.path.exists(self.pasta + '/edicoes'))

    def test_new_copy_failure_removes_the_partial(self):
        self.edita(self.A)
        with patch.object(pv, 'copiar_em_volta', side_effect=OSError('full')):
            self.assertIn('full', self.vai('nova', 'c')['erro'])
        self.assertEqual(os.listdir(self.copias), [])

    def test_corrupted_write_is_caught(self):
        self.edita(self.A)
        de_verdade = pv.exportar_tensor
        with patch.object(pv, 'exportar_tensor', lambda s, n, f: de_verdade(s, n, f) ^ 1):
            self.assertIn('does not match', self.vai('nova', 'c')['erro'])
        self.assertEqual(os.listdir(self.copias), [])

    def test_nothing_edited_no_space_and_busy(self):
        self.assertIn('Nothing edited', self.vai('nova', 'c')['erro'])
        self.edita(self.A)
        with patch.object(srv, 'EXP_FOLGA', 1 << 60):
            self.assertIn('Not enough disk space', self.vai('nova', 'c')['erro'])
        with pv.reserva('Pulse', 'measuring'):
            self.assertIn('Pulse', self.vai('nova', 'c')['erro'])
        self.recusa(lambda: srv.executa('exportar', {'modo': 'nova', 'nome': '../'}), 'name')
        self.assertIn('exportar', srv.SO_DONO)
        e = srv.executa('exportar_estado', {})
        self.assertEqual((e['editados'], e['gravavel'], e['copias']), (1, True, []))


GRUPOS['export_gguf'] = ({'Base': teste_unificacao_Base, 'Exportar': Exportar}, dict(warnings='ignore'))


class Formas(unittest.TestCase):
    """Weight shapes: the curve that places each tensor on the map, and the process that computes them."""
    def test_curva_comeca_no_zero_e_acumula_ate_a_fracao(self):
        with patch.object(model_tabs, 'FRACOES', np.array([0, .125, .25, .5, 1])):
            np.testing.assert_allclose(model_tabs._curva(np.array([.5, .3, .1, .1])), [0, .25, .5, .8, 1])

    def test_curva_nao_depende_do_tamanho(self):
        """Every direction equally strong: the curve is the fraction itself, with 8 directions or with 4096."""
        for n in (8, 256, 4096):
            np.testing.assert_allclose(model_tabs._curva(np.full(n, 1 / n)), model_tabs.FRACOES, atol=1e-9)

    def test_dois_pedidos_um_processo(self):
        class Filho:
            fim = None
            def poll(self): return self.fim
        abertos, junto = [], threading.Barrier(2)

        def popen(*a, **k):
            time.sleep(.05)
            abertos.append(Filho())
            return abertos[-1]

        def mapa(perfil):
            try: junto.wait(2)
            except threading.BrokenBarrierError: pass
            return None, 0, 1
        pede = lambda: model_tabs.weight_shapes_r_mapa(None, {'calcular': 1})
        with tempfile.TemporaryDirectory() as pasta, patch.object(model_tabs, '_FILHOS', {}), patch.object(model_tabs, '_qual', lambda p: ''), patch.object(model_tabs, '_mapa', mapa), \
                patch.object(model_tabs, '_marca', lambda p: pasta + '/missing.json'), patch.object(model_tabs.subprocess, 'Popen', popen):
            ts = [threading.Thread(target=pede) for _ in 'ab']
            [t.start() for t in ts]
            [t.join(10) for t in ts]
            self.assertEqual(len(abertos), 1)
            junto.abort()
            self.assertTrue(pede()['rodando'])
            self.assertEqual(len(abertos), 1)
            abertos[0].fim = 1                                                      # it ended without leaving a mark: it may be tried again
            pede()
            self.assertEqual(len(abertos), 2)


GRUPOS['weight_shapes'] = ({'Formas': Formas}, dict(warnings='ignore'))


class OQueOAjusteMudou(unittest.TestCase):
    """The finetune_diff tab with a planted report: nothing goes out to the internet."""

    def setUp(self):
        self.pasta = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        model_tabs._fd_programa()                                 # from the right place, before the folder is swapped
        p = patch.object(model_tabs, 'FD_PASTA', self.pasta)
        p.start()
        self.addCleanup(p.stop)

    def roda(self, i, relatorio=None, log='', inicio=0, modelo='a/b'):
        d = os.path.join(self.pasta, 'runs', i)
        os.makedirs(d)
        json.dump({'modelo': modelo, 'base': '', 'inicio': inicio}, open(os.path.join(d, 'pedido.json'), 'w'))
        open(os.path.join(d, 'worker.log'), 'w').write(log)
        if relatorio:
            json.dump(relatorio, open(os.path.join(d, 'report.json'), 'w'))
        return d

    RELATORIO = {'model': 'a/b', 'model_commit': '1' * 40, 'base': 'c/d', 'base_commit': '2' * 40, 'seconds': 2, 'bytes_read': 3, 'other_files': {'config.json': 'same'}, 'without_block_map': 0,
                 'only_in_base': [], 'only_in_tuned': ['x.weight'], 'tensors': {
                     'layers.0.mlp.experts.0.down_proj.weight': {'result': 'identical'}, 'layers.0.mlp.experts.1.down_proj.weight': {'result': 'changed', 'change': .05, 'lowest': .01, 'highest': .09},
                     'layers.2.mlp.experts.0.down_proj.weight': {'result': 'not proven'}, 'layers.0.mlp.gate.weight': {'result': 'identical'},
                     'mtp.norm.weight': {'result': 'older base', 'version': '3' * 40, 'date': '2026-12-03', 'proven': True}, 'lm_head.weight': {'result': 'identical'}}}

    def test_resumo_nao_esconde_a_mudanca(self):
        r = model_tabs._fd_resumo(self.RELATORIO)
        self.assertEqual((r['total'], r['camadas'], r['conta']['changed'], r['conta']['identical']), (6, 3, 1, 3))
        p = r['pecas'][0]                                         # the one that changed comes first
        self.assertEqual(p['cel'][0][:5], ['changed', .05, .01, .09, 2])   # one identical and one changed in the same square: it shows as changed
        self.assertEqual(p['cel'][2][0], 'not proven')            # not proven never turns into identical
        self.assertEqual(r['versao'], {'commit': '3' * 40, 'data': '2026-12-03'})
        self.assertEqual(r['only_in_tuned'], {'n': 1, 'nomes': ['x.weight']})
        a = model_tabs._fd_resumo(dict({k: v for k, v in self.RELATORIO.items() if k != 'tensors'}, adapter={'rank': 8, 'alpha': 16, 'touches': ['layers.1.self_attn.q_proj']}))
        self.assertEqual((a['adapter'], a['conta']), ({'rank': 8, 'alpha': 16}, {'added': 1}))

    def test_estado_abre_a_ultima_e_diz_o_erro(self):
        self.assertEqual(model_tabs.finetune_diff_r_estado(None, {})['guardadas'], [])
        self.roda('2026-01-01-000000', self.RELATORIO, inicio=1)
        self.roda('2026-01-02-000000', self.RELATORIO, inicio=2)
        r = model_tabs.finetune_diff_r_estado(None, {})
        self.assertEqual((r['id'], r['res']['model'], r['erro']), ('2026-01-02-000000', 'a/b', ''))
        self.assertIsNone(model_tabs.finetune_diff_r_estado(None, {'tem': r['id']})['res'])
        self.assertEqual(model_tabs.finetune_diff_r_estado(None, {'id': '2026-01-01-000000'})['id'], '2026-01-01-000000')
        self.assertEqual(model_tabs.finetune_diff_r_estado(None, {'id': '../../x'})['id'], '2026-01-02-000000')
        self.roda('2026-01-03-000000', log='\nerror: a/b has only GGUF files. Those can be compared\n', inicio=3)
        self.assertIn('GGUF', model_tabs.finetune_diff_r_estado(None, {})['erro'])

    def test_andamento(self):
        d = self.roda('x', log='5 of 9 tensors sit in files with the same hash; reading the block maps of 4 files\n')
        self.assertEqual(model_tabs._fd_andamento(d)[1], 0)
        open(os.path.join(d, 'worker.log'), 'a').write('compared 1 of 4\ncompared 2 of 4\n')
        self.assertEqual(model_tabs._fd_andamento(d)[1], 45)

    def test_pedido_so_com_nome_de_modelo(self):
        feitos = []
        velha = self.roda('2026-01-01-000000', log='error: x\n', inicio=1)
        with patch.object(model_tabs, '_fd_lanca', lambda pasta, p: feitos.append(p)):
            for ruim in ('', 'so-nome', '-x/y', 'a/b; ls', 'a/b --full', '../x', 'http://outro.com/a/b', 'https://outro.com/a/b', 'a/b\nc'):
                with self.assertRaises(BaseException):
                    model_tabs.finetune_diff_r_comparar(None, {'modelo': ruim})
            self.assertEqual(feitos, [])
            model_tabs.finetune_diff_r_comparar(None, {'modelo': ' https://huggingface.co/a/b-1.5_x ', 'base': 'c/d@main'})
            self.assertEqual(feitos, [{'modelo': 'https://huggingface.co/a/b-1.5_x', 'base': 'c/d@main'}])
            self.assertFalse(os.path.exists(velha))               # the old error does not come back
            with self.assertRaises(BaseException):                # one at a time
                model_tabs.finetune_diff_r_comparar(None, {'modelo': 'a/b'})
        with self.assertRaises(BaseException):
            model_tabs.finetune_diff_r_parar(None, {})

    def test_so_o_dono_manda(self):
        srv = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        model_tabs.finetune_diff_ligar(srv)
        self.assertEqual(srv.SO_DONO, {'finetune_diff_comparar', 'finetune_diff_parar'})
        self.assertEqual(srv.SEM_TRAVA, set(model_tabs.finetune_diff_rotas()))


GRUPOS['finetune_diff'] = ({'OQueOAjusteMudou': OQueOAjusteMudou}, dict(warnings='ignore'))


# ===== prepare for editing (1 Jan) =====
"""Tests of the "Prepare for editing" run (the preparar section of tabs.py). No model, no GPU and no network: they use the
fake session of the `unificacao` group. Run in the panel folder:  venv/bin/python tests.py preparar"""

PREP_PECA = 'blk.3.attn_output.weight'
PREP_MODELO = '/m/Model-Q4-00001-of-00004.gguf'
PREP_DORME = time.sleep


class Preparar(teste_unificacao_Base):
    def setUp(self):
        super().setUp()
        self.vivo, self.pronto, self.ligou, self.porta_presa = True, True, [], False
        tabs.preparar_JOB.update(rodando=False, passo='', pct=0, erro='', fim='')
        tabs.PREP_VEZ.update(feitos={}, atual=None, diz='', falhou=None, erro='')
        tabs.PREP_MAPAS.clear()

        def liga(cmd, **k):
            self.ligou.append(cmd)
            self.vivo = True
            return type('R', (), {'returncode': 0, 'stdout': '', 'stderr': ''})()
        for alvo, nome, novo in [(tabs, 'preparar_SRV', srv), (tabs, 'preparar_PASTA', self.pasta + '/preparar'), (tabs, 'PREP_ESPERA_MODELO', 1), (tabs, 'PREP_ESPERA_MAPA', 1),
                                 (tabs, 'PREP_ESPERA_PORTA', 1), (tabs, 'PREP_LIGAR', ''), (tabs, '_prep_processo', lambda: (1, PREP_MODELO, '1') if self.vivo else None),
                                 (tabs, '_prep_responde', lambda pid: self.pronto),
                                 (tabs.subprocess, 'run', liga), (tabs.time, 'sleep', lambda s: PREP_DORME(min(s, 0.02))),
                                 (srv.sandbox, 'estado_janela', lambda: {'fechada': self.porta_presa or bool(self.s.est['editados']), 'motivo': '', 'ha': None})]:
            p = patch.object(alvo, nome, novo)
            p.start()
            self.addCleanup(p.stop)

    def estado(self):
        tabs.PREP_OLHO.update(t=0, v=None)
        e = tabs.preparar_r_estado(None, {})
        return e, {p['id']: (p['estado'], p['texto']) for p in e['passos']}

    def play(self):
        r = tabs.preparar_r_iniciar(None, {})
        self.espera()
        return r

    def edita(self):
        srv.executa('op', {'t': PREP_PECA, 'op': 'escala', 'v': 3, 'alcance': 'tensor'})
        self.assertFalse(self.s.igual(PREP_PECA))
        self.assertIn(PREP_PECA, self.s.est['editados'])

    def test_tudo_em_ordem(self):
        e, p = self.estado()
        self.assertTrue(e['pronto'])
        self.assertEqual(e['frase'], 'Ready for editing')
        self.assertTrue(self.play()['ok'])
        e, p = self.estado()
        self.assertEqual([x[0] for x in p.values()], ['ok'] * 5)
        self.assertEqual(tabs.PREP_VEZ['feitos']['original'], ('ok', 'nothing was edited'))
        self.assertEqual(tabs.PREP_VEZ['feitos']['modelo'], ('ok', 'Model-Q4'))
        self.assertEqual(self.ligou, [])
        self.assertTrue(self.s.igual())

    def test_devolve_o_que_estava_editado(self):
        self.edita()
        e, p = self.estado()
        self.assertFalse(e['pronto'])
        self.assertEqual(p['original'], ('nao', '1 tensor edited'))
        self.assertEqual(p['porta'][0], 'nao')
        self.assertEqual(e['frase'], 'Weights at original: 1 tensor edited')
        self.assertTrue(self.play()['ok'])
        self.assertTrue(self.s.igual())
        self.assertEqual(self.s.est['editados'], {})
        self.assertEqual(tabs.PREP_VEZ['feitos']['original'], ('ok', '1 tensor put back to the original'))
        e, p = self.estado()
        self.assertTrue(e['pronto'])
        self.assertEqual(srv.HIST[-1]['desc'], 'restore tudo')            # the Editor's Undo brings the edit back
        srv.executa('desfazer', {})
        self.assertFalse(self.s.igual(PREP_PECA))

    def test_pesos_em_uso_nada_e_tocado(self):
        self.edita()
        f = pv.pegar('Another job', 'case 1')
        r = tabs.preparar_r_iniciar(None, {})
        self.assertFalse(r['ok'])
        self.assertIn('in use by Another job (case 1)', r['erro'])
        self.assertFalse(self.s.igual(PREP_PECA))                              # the other job's edit stayed where it was
        e, p = self.estado()
        self.assertEqual(p['livre'][0], 'falhou')
        self.assertIn('in use by Another job', e['frase'])
        self.assertTrue(e['falhou'])
        pv.soltar(f)
        e, p = self.estado()
        self.assertEqual(p['livre'], ('ok', 'free'))
        self.assertFalse(e['falhou'])

    def test_modelo_fora_sem_comando(self):
        self.vivo = False
        e, p = self.estado()
        self.assertEqual(p['modelo'], ('nao', 'down'))
        self.assertEqual(p['mapa'][0], 'espera')
        self.play()
        self.assertEqual(self.ligou, [])
        e, p = self.estado()
        self.assertEqual(p['modelo'][0], 'falhou')
        self.assertIn('LIVE_WEIGHTS_START', e['frase'])

    def test_modelo_fora_liga_e_espera(self):
        self.vivo = False
        with patch.object(tabs, 'PREP_LIGAR', 'systemctl start "my model"'):
            self.play()
        self.assertEqual(self.ligou, [['systemctl', 'start', 'my model']])
        e, p = self.estado()
        self.assertTrue(e['pronto'])

    def test_modelo_nao_responde(self):
        self.pronto = False
        self.play()
        e, p = self.estado()
        self.assertEqual(p['modelo'][0], 'falhou')
        self.assertIn('still loading', p['modelo'][1])
        self.assertEqual(tabs.preparar_JOB['erro'], p['modelo'][1])

    def test_mapa_espera_o_motor_acabar(self):
        self.s.est['carregando'] = {'visto': [1, 1], 'iguais': 0}
        e, p = self.estado()
        self.assertEqual(p['mapa'], ('nao', f'incomplete: {len(self.s.ende)} found, the engine is still loading'))
        voltas = []

        def sessao():
            voltas.append(1)
            if len(voltas) == 3:
                self.s.est.pop('carregando', None)
            return self.s
        with patch.object(srv, 'sessao', sessao):
            self.play()
        self.assertGreaterEqual(len(voltas), 3)
        self.assertEqual(tabs.PREP_VEZ['feitos']['mapa'], ('ok', f'{len(self.s.ende)} of {len(self.s.tensores)} tensors on the GPU'))

    def test_mapa_que_nao_fecha(self):
        self.s.est['carregando'] = {'visto': [1, 1], 'iguais': 0}
        self.play()
        e, p = self.estado()
        self.assertEqual(p['mapa'][0], 'falhou')
        self.assertEqual(p['original'][0], 'ok')                          # stopped at the map: nothing was put back

    def test_mapa_menor_que_o_ja_visto_avisa(self):
        tabs._prep_maior_mapa(PREP_MODELO.replace('/m/', '/other/'), 99)
        self.s.modelo = PREP_MODELO
        self.play()
        self.assertEqual(tabs.PREP_VEZ['feitos']['mapa'][0], 'aviso')
        e, p = self.estado()
        self.assertEqual(p['mapa'], ('aviso', f'{len(self.s.ende)} of {len(self.s.tensores)} tensors on the GPU; it used to be 99'))
        self.assertTrue(e['pronto'])

    def test_porta_que_nao_reabre(self):
        self.porta_presa = True
        self.play()
        e, p = self.estado()
        self.assertEqual(p['porta'][0], 'falhou')
        self.assertIn('still closed', e['frase'])

    def test_estado_durante_o_play(self):
        self.pronto = False
        with patch.object(tabs, 'PREP_ESPERA_MODELO', 5):
            self.assertTrue(tabs.preparar_r_iniciar(None, {})['ok'])
            for _ in range(200):
                if tabs.PREP_VEZ['diz']:
                    break
                PREP_DORME(0.01)
            e, p = self.estado()
            self.assertTrue(e['rodando'])
            self.assertEqual([x[0] for x in p.values()], ['ok', 'rodando', 'espera', 'espera', 'espera'])
            self.assertEqual(e['frase'], 'Model up: waiting for the model to answer')
            self.assertFalse(tabs.preparar_r_iniciar(None, {})['ok'])            # a second click does not get in the way
            self.assertEqual(tabs.PREP_VEZ['falhou'], None)
            self.pronto = True
            self.espera()
        self.assertTrue(self.estado()[0]['pronto'])

    def test_ligado_ao_servidor(self):
        with patch.object(tabs, 'preparar_SRV', None):
            tabs.preparar_ligar(srv)
        self.assertIn('preparar_iniciar', srv.SO_DONO)
        self.assertLessEqual(set(tabs.preparar_rotas()), srv.SEM_TRAVA)


GRUPOS['preparar'] = ({'Preparar': Preparar}, dict(warnings='ignore'))


# ===== saving and reading the pulse, 3D architecture, two calculations (1 Jan) =====
class PulsoSalvar(Metodos):
    """Save edit in the Pulse tab: a file the Weight editor opens, made without touching the loaded model."""

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(1)
        self.V, self.W = (rng.standard_normal((self.N, 12)).astype('f4') for _ in 'ab')
        self.i, self.base = '20260101-000000', '20251231-000000'
        for k, x in ((self.i, self.V), (self.base, self.W)):
            np.save(f'{self.pasta}/casos/{k}.npy', x)
        self.poe(f'{self.pasta}/casos/{self.base}.json', {'id': self.base, 'pergunta': 'b', 'quando': 'x', 'fim': 1, 'dose': 1, 'ajuste': [{'camada': 2, 'modo': 'afrouxar'}]})
        self.caso = {'id': self.i, 'pergunta': 'Who is ../mine?', 'quando': 'x', 'fim': 1, 'dose': 2, 'base': self.base, 'ajuste': [{'camada': 2, 'modo': 'afrouxar'}, {'camada': 4, 'modo': 'tensionar'}]}
        self.poe(f'{self.pasta}/casos/{self.i}.json', self.caso)
        p = patch.object(tabs, 'pulse_FAMILIAS', ('attn_output', 'ssm_out'))
        p.start()
        self.addCleanup(p.stop)

    def bytes_de(self, n):
        e = self.s.ende[n]
        return bytes(self.s.mem.b[e:e + self.s.tensores[n]['bytes']])

    def religa(self, nome):
        """{tensor: bytes} after turning the saved edit on; the weights are put back."""
        srv.a_carregar(self.s, {'nome': nome})
        pego = {n: self.bytes_de(n) for n in list(self.s.est['editados'])}
        for n in pego:
            pv.posse_restaurar(self.s, n)
        self.assertTrue(self.s.igual())
        return pego

    def confere(self, pego, forca):
        """What came back is what the Pulse itself writes, with the starting case underneath at its own strength."""
        self.assertEqual(len(pego), 4)
        for n, b in pego.items():
            k = int(n.split('.')[1])
            ds = [(self.W[2], 1), (self.V[2], forca)] if k == 2 else [(self.V[4], -forca)]
            pv.aplicar_direcao(self.s, np.array([d for d, _ in ds]) if len(ds) > 1 else ds[0][0], [f for _, f in ds] if len(ds) > 1 else ds[0][1], [n[:-7]], quieto=True)
            self.assertEqual(b, self.bytes_de(n), n)
            pv.posse_restaurar(self.s, n)

    def test_salva_sem_tocar_no_modelo_e_religa_igual(self):
        self.assertEqual(tabs._pulse_salva(self.caso), '')
        r = tabs.pulse_r_salvar(None, {'id': self.i})
        self.assertEqual((r['nome'], r['tensores'], tabs._pulse_salva(self.caso)), ('pulse-Who-is-mine-' + self.i, 4, r['nome']))
        self.assertEqual(tabs.pulse_r_salvar(None, {'id': self.i})['nome'], r['nome'])               # again: the same file
        self.assertTrue(self.s.igual())                                                              # nothing was written to the model
        self.assertEqual([(e['nome'], e['tensores'], e['serve']) for e in srv.a_edicoes(self.s, {})['edicoes']], [(r['nome'], 4, True)])
        self.confere(self.religa(r['nome']), 2)

    def test_outra_forca_e_outro_arquivo(self):
        nome = tabs.pulse_r_salvar(None, {'id': self.i})['nome']
        forte = tabs.pulse_r_salvar(None, {'id': self.i, 'forca': '4.5'})['nome']
        self.assertEqual(forte, nome + '-strength-4-5')
        self.assertEqual((self.le(f'{self.pasta}/casos/{self.i}.json'), tabs._pulse_salva(self.caso)), (self.caso, nome))
        self.confere(self.religa(forte), 4.5)
        self.confere(self.religa(nome), 2)

    def test_recusas(self):
        for f in ('0', '9', 'x', 'nan', '-2'):
            self.recusa(lambda: tabs.pulse_r_salvar(None, {'id': self.i, 'forca': f}), 'from 0.25 to 8')
        self.poe(f'{self.pasta}/casos/{self.i}.json', dict(self.caso, ajuste=[]))
        self.recusa(lambda: tabs.pulse_r_salvar(None, {'id': self.i}), 'no adjustment')
        self.poe(f'{self.pasta}/casos/{self.i}.json', dict(self.caso, base='', ajuste=[{'camada': 99, 'modo': 'afrouxar'}]))
        np.save(f'{self.pasta}/casos/{self.i}.npy', np.ones((100, 7), 'f4'))
        self.recusa(lambda: tabs.pulse_r_salvar(None, {'id': self.i}), 'another model')
        self.assertEqual(glob.glob(self.pasta + '/edicoes/*'), [])


class PulsoCanais(unittest.TestCase):
    """The state of each stream, read from the last measurement."""

    def setUp(self):
        self.dir, self.i = tempfile.mkdtemp(), '20260101-000000'
        self.addCleanup(shutil.rmtree, self.dir)
        for alvo, k, v in ((tabs, 'CASOS', self.dir), (pv, 'fim', teste_unificacao_Base.fim)):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        g = np.random.default_rng(0)
        self.H = np.cumsum(g.standard_normal((3, 6, 4, 2)) @ g.standard_normal((2, 32)), axis=1).astype('f4')             # each layer adds two outputs with one weight per stream
        self.grava(0, self.H)

    def grava(self, n, H, pal=('a', 'b', 'c'), cheio=True):
        np.savez(f'{self.dir}/{self.i}-caminho{n}.npz', H=H.mean(2), pecas=np.array(pal), **({'cheio': H.reshape(*H.shape[:2], -1)} if cheio else {}))

    def le(self, **q):
        return json.loads(json.dumps(tabs.pulse_r_canais(None, dict(q, id=self.i)), allow_nan=False))

    def test_tamanho_e_diferenca(self):
        B = self.H.copy()
        B[:, 4:, 1] *= 1.5
        self.grava(1, B)
        r = self.le(n='1', com='0')
        self.assertEqual((r['palavras'], r['camadas'], r['canais'], len(r['mudou']), len(r['mudou'][0])), (['a', 'b', 'c'], 6, 4, 3, 6))
        self.assertEqual((r['mudou'][0][3], r['mudou_canal'][4][0], r['mudou_canal'][4][2:]), (0, 0, [0, 0]))
        x = [100 * np.linalg.norm(.5 * self.H[p, 4, 1]) / np.linalg.norm(self.H[p, 4]) for p in range(3)]                # % of the whole state, not of the stream
        self.assertAlmostEqual(r['mudou_canal'][4][1], float(np.mean(x)), 2)
        self.assertAlmostEqual(r['mudou'][2][4], float(x[2]), 2)
        self.assertAlmostEqual(r['tamanho'][5][2], float(np.linalg.norm(B[:, 5, 2], axis=1).mean()), 2)
        self.assertAlmostEqual(self.le(camada='4', palavra='2', canal='1', n='1')['valores'][7], float(B[2, 4, 1, 7]), 4)

    def test_leitura_no_meio_da_escrita(self):
        self.assertEqual(self.le()['rasgadas'], [])
        R = self.H.copy()
        R[1, 3, 2, :9] = R[1, 4, 2, :9]                      # word 1 was read with a piece of the next layer
        self.grava(0, R)
        self.assertEqual(self.le()['rasgadas'], [[1, 3], [1, 4]])
        R = self.H + 0
        R[:, 1:] += np.random.default_rng(2).standard_normal((3, 1, 4, 32)).astype('f4')
        self.grava(0, R)
        self.assertEqual(self.le()['rasgadas'], [])          # layer 1 adds one more thing in every word: not a bad reading
        self.grava(0, np.random.default_rng(1).standard_normal((3, 6, 4, 32)).astype('f4'))
        self.assertIsNone(self.le()['rasgadas'])             # another way of adding: the math does not hold
        self.grava(0, self.H[:, :, :1])
        self.assertIsNone(self.le()['rasgadas'])

    def test_recusas(self):
        self.grava(1, self.H, cheio=False)
        self.grava(2, self.H, pal=('a', 'x', 'c'))
        for parte, q in (('No reading', {'n': 7}), ('only the mean', {'n': 1}), ('different words', {'com': 2}), ('Outside the reading', {'camada': 6}), ('Outside the reading', {'camada': 0, 'canal': 4})):
            with self.assertRaises(SystemExit) as e:
                self.le(**q)
            self.assertIn(parte, e.exception.msg)


class Arquitetura3D(ManualDoModelo):
    """3D architecture with a toy GGUF: the parts come from the header, the colors only from what the other tabs saved for this same file."""

    def setUp(self):
        super().setUp()
        self.ah.READINGS, self.ah.MEASURES = self.t + '/lidas', self.t + '/medidas'
        for k, v in (('RM_PASTA', self.t + '/rm'), ('LT_PASTA', self.t + '/lt'), ('TE_PASTA', self.t + '/te'), ('moe_scanner_aba_PASTA', self.t + '/moe'), ('_A3', {'marca': None, 'pecas': {}, 'curto': None})):
            p = patch.object(self.m, k, v)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(tabs, '_insp_modelos', lambda: {m['nome']: m for m in self.lista})
        p.start()
        self.addCleanup(p.stop)
        for d in ('rm', 'lt', 'te/indexes', 'moe', 'lidas', 'medidas'):
            os.makedirs(f'{self.t}/{d}')

    def abre(self, **q):
        r = json.loads(json.dumps(self.m.architecture_3d_r_estado(None, q), allow_nan=False))
        self.assertNotIn('erro', r)
        return r, {i: (r['tipos'][k], c, e) for i, k, c, e in r['pecas']}

    def peca(self, i, **q):
        return json.loads(json.dumps(self.m.architecture_3d_r_peca(None, dict(q, id=i)), allow_nan=False))

    def guarda(self, onde, dado):
        with open(f'{self.t}/{onde}', 'w', encoding='utf-8') as f:
            json.dump(dado, f)

    def test_pecas_saem_do_cabecalho(self):
        a = self.misto(**{'attention.head_count': 2, 'ple.heads_per_ngram': 3})
        r, ps = self.abre()
        conta = collections.Counter(k for k, _, _ in ps.values())
        self.assertEqual(dict(conta), {'memory_block': 4, 'memory_head': 16, 'attention_block': 1, 'attention_head': 2, 'router': 5, 'expert': 30, 'shared_expert': 5, 'ngram_block': 1, 'ngram_head': 3,
                                       'word_table': 1, 'ngram_table': 1, 'output': 1, 'mixer_output': 1})
        self.assertEqual((r['canais'], ps['L02.attention'], ps['L01.ngram'], ps['output.weight'], {e for _, _, e in ps.values()}), (3, ('attention_block', 2, 1), ('ngram_block', 1, 1), ('output', -1, 1), {1}))
        ts = pv.ler_gguf(a)
        inteiras = [self.peca(i) for i, (k, _, _) in ps.items() if not k.endswith('_head')]
        self.assertEqual(sorted({n for p in inteiras for n in p['tensores']}), sorted(ts))                 # no tensor left out
        self.assertEqual(sum(p['bytes'] for p in inteiras), sum(t['bytes'] for t in ts.values()))          # and none counted twice
        self.assertEqual(self.peca('L01.expert.3')['tensores'], [f'blk.1.ffn_{x}_exps.weight' for x in ('gate', 'up', 'down')])
        self.assertEqual(self.peca('L00.memory_head.1')['dentro_de'], 'L00.memory')

    def test_modelo_comum_sem_especialistas_nem_memoria(self):
        ts = [['token_embd.weight', [8, 20]], ['output_norm.weight', [8]]]
        for c in range(2):
            ts += [[f'blk.{c}.{t}', d] for t, d in (('attn_norm.weight', [8]), ('attn_q.weight', [8, 8]), ('attn_output.weight', [8, 8]), ('ffn_norm.weight', [8]), ('ffn_gate.weight', [8, 16]), ('ffn_up.weight', [8, 16]), ('ffn_down.weight', [16, 8]))]
        self.gguf('comum.gguf', 'llama', ts, **{'block_count': 2, 'attention.head_count': 4})
        r, ps = self.abre()
        self.assertEqual(dict(collections.Counter(k for k, _, _ in ps.values())), {'attention_block': 2, 'attention_head': 8, 'dense': 2, 'other': 3, 'word_table': 1})
        self.assertEqual(r['canais'], 0)

    def test_medidas_das_outras_abas_acendem(self):
        a = self.misto(**{'attention.head_count': 2})
        antes = self.abre()[0]['marca']
        self.assertEqual(self.m.architecture_3d_r_estado(None, {'desde': antes}), {'igual': 1, 'marca': antes})
        tam = os.path.getsize(a)
        self.guarda('rm/misto.json', {'tam': tam, 'camadas': [{'l': 0, 'mediana': 2., 'muito': 1, 'alfa': .5, 'h': [[3, 150., 90., 200., -.1, .2, .7]]}]})
        self.guarda('lt/misto.json', {'tam': tam, 'pares': {'0-1': [[2, 5, .9]]}})
        os.makedirs(self.t + '/moe/misto')
        self.guarda('moe/misto/indice.json', {'caminhos': [a], 'camadas': [4]})
        np.savez(self.t + '/moe/misto/escrita_04.npz', norma=np.arange(6.), estavel=np.arange(6.) + 1, efetivo=np.arange(6.) + 2, c_norma=np.array([7.]), c_estavel=np.array([8.]), c_efetivo=np.array([9.]))
        np.savez(self.t + '/moe/misto/roteador.npz', camadas=np.array([4]), viz=np.array([[1, 0, 3, 2, 5, 4]]), cos=np.full((1, 6), .5), norma=np.ones((1, 6)), efetivo=np.array([3.]), estavel=np.array([2.]))
        self.ah.readings = lambda: [{'id': 'r1', 'model': 'misto'}, {'id': 'r2', 'model': 'another'}]
        self.guarda('lidas/r1.json', {'layers': [2], 'heads': 2})
        self.guarda('medidas/r1-2.json', {'layer': 2, 'heads': [{'change': .25}, {'change': None}]})
        r, ps = self.abre(desde=antes)
        self.assertEqual(r['falhas'], [])
        self.assertNotEqual(r['marca'], antes)
        self.assertEqual({i for i, (_, _, e) in ps.items() if e == 3}, {'L02.attention', 'L02.attention_head.0', 'L02.attention_head.1'})
        self.assertEqual({i for i, (_, _, e) in ps.items() if e == 2}, {'L00.memory', 'L00.memory_head.3', 'L00.expert.2', 'L01.expert.5', 'L04.router', 'L04.shared_expert', *(f'L04.expert.{e}' for e in range(6))})
        self.assertEqual(self.peca('L00.expert.2')['irmas'], ['L01.expert.5'])
        self.assertEqual(self.peca('L00.memory_head.3')['medidas_pesos']['half-life (tokens)'], 150)
        x = self.peca('L04.expert.2')
        self.assertEqual((x['medidas_pesos']['write norm'], x['medidas_pesos']['closest key in the layer'], x['evidencias'][0][:11]), (2, 'expert 3 (cosine 0.5)', 'MoE scanner'))
        self.assertEqual((self.peca('L04.shared_expert')['medidas_pesos']['stable rank'], self.peca('L02.attention_head.0')['medidas_uso']['change in the answer with the head removed']), (8, .25))

    def test_medida_de_outro_arquivo_ou_estragada_nao_entra(self):
        a = self.misto()
        self.guarda('rm/misto.json', {'tam': os.path.getsize(a) + 1, 'camadas': [{'l': 0, 'mediana': 2., 'muito': 1, 'alfa': .5, 'h': []}]})      # measured before the file changed
        with open(self.t + '/lt/misto.json', 'w') as f:
            f.write('{"broken')
        r, ps = self.abre()
        self.assertEqual({e for _, _, e in ps.values()}, {1})
        self.assertEqual(len(r['falhas']), 1)
        self.assertIn('Twin layers', r['falhas'][0])

    def test_sem_modelo_e_peca_desconhecida(self):
        self.assertIn('No model was found', self.m.architecture_3d_r_estado(None, {})['erro'])
        self.misto()
        with patch.object(pv, 'fim', teste_unificacao_Base.fim), self.assertRaises(SystemExit) as e:
            self.peca('L99.nothing')
        self.assertIn('Part not found', e.exception.msg)

    def test_rotas_e_pagina(self):
        s = SimpleNamespace(SEM_TRAVA=set(), SO_DONO=set())
        with patch.object(self.m, 'architecture_3d_SRV', None):
            self.m.architecture_3d_ligar(s)
        self.assertEqual((s.SEM_TRAVA, s.SO_DONO), (set(self.m.architecture_3d_rotas()), set()))               # it only reads
        for n, f in self.m.architecture_3d_rotas().items():
            self.assertIs(srv.ROTAS[n], f)
        self.assertIn(b'<title>3D architecture - Live weights</title>', srv._pagina('architecture_3d.html'))
        self.assertIn('architecture_3d', srv.NOVAS)


class DuasContas(unittest.TestCase):
    def test_forma_de_matriz_quase_constante(self):
        """The mean is a million times the variation: taken out after the product, the rounding showed up as shape."""
        R = np.random.default_rng(3).standard_normal((3000, 8)) * np.array([1e-1, 5e-2, 3e-2, 2e-2, 1e-2, 1e-2, 1e-2, 1e-2])
        A = (1000 + R).astype(np.float32)
        X = A.astype(np.float64)
        for lado, k in ((X - X.mean(0), 2), (X - X.mean(1, keepdims=True), 3)):
            certo = np.linalg.svd(lado, compute_uv=False) ** 2
            np.testing.assert_allclose(model_tabs._forma(A)[k], certo / certo.sum(), atol=1e-4)

    def test_a_decisao_usa_o_p_inteiro(self):
        o = [('1', i >= 9, 0.) for i in range(40)]
        n = [('1', i < 9 or i >= 12, 0.) for i in range(40)]                     # won 9, lost 3
        r = measurements.pareado(o, n)
        self.assertEqual((r['ganhou'], r['perdeu'], r['p_exato'], r['p']), (9, 3, pv.mcnemar(3, 9, unilateral=True), round(pv.mcnemar(3, 9, unilateral=True), 4)))
        self.assertNotEqual(r['p'], r['p_exato'])


for filha, mae in ((PulsoSalvar, Metodos), (Arquitetura3D, ManualDoModelo)):        # only the setup is shared: the tests of the other class already run in their own group
    for n in dir(mae):
        if n.startswith('test'):
            setattr(filha, n, None)

GRUPOS['pulse_save'] = ({'PulsoSalvar': PulsoSalvar, 'PulsoCanais': PulsoCanais}, dict(warnings='ignore'))
GRUPOS['architecture_3d'] = ({'Arquitetura3D': Arquitetura3D}, dict(warnings='ignore'))
GRUPOS['calculations'] = ({'DuasContas': DuasContas}, dict(warnings='ignore'))


def _roda(nome, resto):
    g = GRUPOS[nome]
    if callable(g):
        return g()
    m = types.ModuleType('teste_' + nome)
    m.__dict__.update(g[0])
    unittest.main(m, argv=['tests.py ' + nome, *resto], **g[1])


if __name__ == '__main__':
    if len(sys.argv) > 1:
        if sys.argv[1] not in GRUPOS:
            sys.exit('usage: tests.py [' + '|'.join(GRUPOS) + ' [TESTE]]')
        _roda(sys.argv[1], sys.argv[2:])
    else:
        ruins = []
        for nome in GRUPOS:
            print('=====', nome, flush=True)
            if subprocess.run([sys.executable, os.path.abspath(__file__), nome]).returncode:
                ruins.append(nome)
        print('=====', 'FAILED: ' + ', '.join(ruins) if ruins else 'all groups passed', flush=True)
        sys.exit(bool(ruins))
