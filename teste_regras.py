"""Protocol tests with the real generators and simulated memory."""
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import entorno
import regras as r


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
    def test_estatistica(self):
        for perdas, ganhos, p in [(0,0,1), (5,0,.0625), (1,7,.0703125), (2,2,1)]:
            self.assertEqual(r.mcnemar(perdas, ganhos), p)
            self.assertEqual(r.mcnemar(ganhos, perdas), p)
        self.assertEqual(r.holm(dict(a=.01,b=.024,c=.1)), {'a','b'})
        self.assertEqual(r.holm(dict(a=.017,b=.018,c=.019)), set())
        lo, hi = r.intervalo(0,0,120)
        self.assertAlmostEqual(hi, 100*(1-.025**(1/120)))
        self.assertAlmostEqual(lo,-hi)
        self.assertGreater(r.intervalo(0,0,15)[1],10)
        self.assertLess(r.intervalo(30,2,120)[1],0)

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'dossie.txt').exists(), 'dossie.txt is not part of this repository')
    def test_nomes(self):
        texto = (Path(__file__).resolve().parents[1]/'dossie.txt').read_text('utf8')
        tipos = set(re.findall(r'^- ([\w.]+) \| nome:', texto, re.M))
        self.assertEqual(len(tipos),47)
        for k in tipos | {'ffn_up','ffn_down','ffn_gate'}:
            self.assertNotEqual(r.papel(k),r.DESCONHECIDO,k)
        self.assertEqual(r.papel('novo'),r.DESCONHECIDO)
        nomes = list(r.PAPEIS.values())+[r.DESCONHECIDO,r.SEM,r.INCOMPLETO,r.TRIAGEM,r.INC,r.PEQUENA,
                                         r.MAIS,r.MENOS,r.COLAPSO,'Camada 47 · atenção','Camada 0 · estado']
        nomes += [f'{e} em {a.lower()}' for e in (r.MAIS,r.MENOS) for a in entorno.ROTULO.values()]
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
            v = r.corrigir(resposta,g,tipo)
            self.assertEqual((v['acerto'],v['formato']),(acerto, formato))

    def test_plano(self):
        nomes = [f'blk.{i}.ssm_out.weight' for i in reversed(range(48))]
        s = SimpleNamespace(tensores={k:{'tipo':'F32'} for k in nomes}, ende=nomes)
        p = r.plano(s,['ssm_out.weight'],{'F32'})
        self.assertEqual(p['ssm_out.weight']['alvos'],[nomes[47-i] for i in (6,18,30,42)])
        self.assertEqual(len(p),49)

    def test_restauracao_incorreta(self):
        m = ModeloFalso()
        m.falhar = False
        with patch.object(m, 'restaurar', lambda alvo: None):
            with self.assertRaises(r.RestauracaoFalhou):
                r.intervir(m, ['a', 'b'], lambda: None)

    def test_decisoes(self):
        def tabela(p, g, m, n):
            return dict(n=n, perdas=p, ganhos=g, original=m+p, atual=m+g,
                        D=100*(g-p)/n, p=r.mcnemar(p,g))
        a = tabela(5,0,1,7)
        b = tabela(8,0,1,15)
        c = {'A':dict(total=tabela(18,0,12,56), assuntos={'datas':a}),
             'B':dict(total=tabela(32,0,30,120), assuntos={'datas':b})}
        d = dict(plano={'0':dict(papel='Camada 0 · estado',alvos=['a'])},
                 condicoes={'0':c}, medidas={}, controles={}, niveis={'datas':{'apto':True}}, frases={})
        def efeito():
            return r.resultados(d)[0]['0']['nome']
        self.assertEqual(efeito(), r.MENOS)
        c['C'] = dict(assunto='datas', total=tabela(18,0,18,60))
        self.assertEqual(efeito(), 'Menos acertos em dates')
        d['niveis']['datas']['apto'] = False
        self.assertEqual(efeito(), r.MENOS)
        d['controles']['10'] = dict(total=dict(D=30))
        self.assertEqual(efeito(), r.INC)
        d['controles'].clear()
        c['B']['total'] = tabela(0,0,50,120)
        self.assertEqual(efeito(), r.PEQUENA)
        c['A']['total'] = tabela(0,8,20,56)
        c['B']['total'] = tabela(0,32,30,120)
        self.assertEqual(efeito(), r.MAIS)
        del c['B']
        self.assertEqual(efeito(), r.TRIAGEM)
        d['plano']['0']['alvos'] = []
        d['condicoes'].clear()
        self.assertEqual(efeito(), r.SEM)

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
                raise r.TempoEsgotado()
        with tempfile.TemporaryDirectory() as pasta, patch.object(m, 'responder', responder):
            arquivo = Path(pasta)/'regras.json'
            d = r.protocolo(m, arquivo, passo=parar)
            for res in d['resultados'].values():
                self.assertEqual(res['efeito'], r.MENOS)
            d = r.protocolo(m, arquivo)
            for res in d['resultados'].values():
                self.assertEqual(res['efeito'], r.MENOS+' em dates')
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
                r.protocolo(m, arquivo)
            self.assertEqual(len(json.loads(arquivo.read_text('utf8'))['condicoes']), 3)

    @unittest.skipUnless(importlib.util.find_spec('formas'), 'the formas module is not part of this repository')
    def test_integracao(self):
        import nomes
        import formas
        m = ModeloFalso()
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            d = r.protocolo(m,pasta/'regras.json', minutos=0)
            self.assertEqual(m.chamadas,0)
            self.assertFalse(m.mem)
            humano = dict(por='humano', nome='My name')
            with patch.object(nomes,'ARQ',str(pasta/'nomes.json')), patch.object(nomes,'PASTA',pasta):
                nomes._salva(dict(nomes={},camadas={'0':humano}))
                original = Path(nomes.ARQ).read_bytes()
                nomes._publicar_regras(d)
                nomes._publicar_regras(d)
                self.assertEqual((pasta/'nomes.json.antes-regras').read_bytes(), original)
                self.assertEqual(nomes._carrega()['camadas']['0'],humano)
            with patch.object(formas,'PASTA',pasta), patch.object(formas,'_perfis',return_value={'27B':{}}), patch.object(formas,'_tensores',return_value=['blk.2.ffn_down.weight']):
                (pasta/'nomes_27B.json').write_bytes(b'{}')
                r.gerar_perfil('27B')
                r.gerar_perfil('27B')
                self.assertEqual((pasta/'nomes_27B.json.antes-regras').read_bytes(), b'{}')
                self.assertEqual(json.loads((pasta/'nomes_27B.json').read_text('utf8'))['nomes'],
                                 {'ffn_down.weight':[r.papel('ffn_down'),r.SEM]})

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
            with patch.object(r.time, 'monotonic', side_effect=lambda: tempo[0]):
                d = r.protocolo(m, Path(pasta)/'regras.json', minutos=100, passo=progresso)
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
            with patch.object(r.time, 'monotonic', side_effect=lambda: tempo[0]), patch.object(m, 'responder', resposta):
                d = r.protocolo(m, arq, minutos=100, passo=progresso)
            self.assertTrue(all(x['efeito']==r.TRIAGEM for x in d['resultados'].values()))
            self.assertFalse(m.mem)
            d = r.protocolo(m, arq)
            self.assertEqual(d['resumo']['confirmadas'],11)

    def test_protocolo(self):
        with tempfile.TemporaryDirectory() as pasta:
            arq = Path(pasta)/'regras.json'
            m = ModeloFalso()
            d = r.protocolo(m,arq)
            self.assertFalse(m.mem)
            self.assertEqual(d['resultados']['0']['efeito'],r.INCOMPLETO)
            self.assertEqual(d['resultados']['1']['efeito'],r.COLAPSO)
            self.assertEqual(d['resumo']['confirmadas'],10)
            self.assertEqual(len(d['controles']),2)
            self.assertEqual(d['frases']['1'],'contagem')
            a = d['condicoes']['1']['A']
            self.assertEqual((a['total']['n'],a['assuntos']['humano']['n']),(56,8))
            self.assertEqual(len(d['condicoes']['1']['B']['respostas']),120)
            self.assertEqual(len(d['itens']),len({x['p'] for x in d['itens'].values()}))
            d = r.protocolo(m,arq)
            self.assertEqual(d['resumo']['confirmadas'],11)
            antes = m.chamadas
            r.protocolo(m,arq)
            self.assertEqual((m.chamadas,m.escolhas),(antes,11))
            self.assertEqual(json.loads(arq.read_text('utf8'))['resumo']['ruido'],0)


if __name__ == '__main__':
    unittest.main()

