"""All the panel tests, no model needed.

  tests.py                 runs every group, each in its own process
  tests.py GROUP [TEST]    runs one group (or one test, e.g. tests.py partial_load Servidor.test_registro)"""
import contextlib
import copy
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
        self.assertEqual(set(tabs.pulse_rotas()) - s.SO_DONO, {'pulse_estado', 'pulse_mapa', 'pulse_medidas'})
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
