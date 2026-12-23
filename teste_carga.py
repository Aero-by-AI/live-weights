"""Tests of the Partial load tab. No model, no GPU and no network: /proc is a fake folder, the engine memory is a plain file,
the GGUF has a few MB and the fake engine is a thread that obeys `layers` and `trace`."""
import contextlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import pesos_vivo as pv
import pesos_servidor as srv
import carga
import posse
import trabalho
import troca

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


class Sessao(pv.Sessao):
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
                    vazio = pv.amostra_disco(t, 0, 32) == carga.marca(n)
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
    for d in (raiz + '/controle', f'{p}/proc/self', f'{p}/drm/card0/device', f'{p}/drm/card1/device', p + '/real', p + '/carga'):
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


class Base(unittest.TestCase):
    def setUp(self):
        self.p = p = tempfile.mkdtemp(dir=os.environ.get('CARGA_TMP'))
        self.addCleanup(shutil.rmtree, p, True)
        self.bytes = modelo()
        monta(p, self.bytes)
        self.raiz, self.ctl = f'{p}/proc/{PID}/root', f'{p}/proc/{PID}/root/controle'
        self.s = Sessao(self.raiz, '/modelos/m.gguf', p + '/estado.json', p + '/mem')
        self.diario = []
        for x in (patch.object(carga, 'PROC', p + '/proc'), patch.object(carga, 'DRM', p + '/drm'), patch.object(carga, 'PASTA', p + '/carga'),
                  patch.object(carga, 'SRV', srv), patch.object(srv, 'sessao', lambda: self.s), patch.object(srv, '_diario', lambda **k: self.diario.append(k)),
                  patch.object(pv, 'fim', self.fim)):
            x.start()
            self.addCleanup(x.stop)
        trabalho.DONO = None
        srv.HIST.clear()
        carga.ULTIMA.clear()
        carga.RESULTADO.clear()
        for j in (troca.JOB, carga.JOB_CRIAR, carga.JOB_ANALISE):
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

    def espera(self, job=troca.JOB, erro=''):
        self.ate(lambda: not job['rodando'])
        self.assertIn(erro, job['erro']) if erro else self.assertEqual(job['erro'], '')
        self.assertEqual(trabalho.ocupado(), '')


class Camadas(Base):
    def test_le_o_status(self):
        d = carga.r_estado(None, {})
        self.assertEqual([d['controle'][k] for k in ('target', 'applied', 'min', 'max', 'error')], [48, 48, 42, 48, ''])
        self.assertEqual(d['controle']['camadas'][4], [46, 1919215488, 0])
        self.assertEqual((d['vram'], d['ram']), ([70 << 30, 96 << 30], [21000000 << 10, 32000000 << 10]))      # the large card, not the first one
        self.assertEqual((d['motor'], d['real'], d['interruptor']), ('m.gguf', self.p + '/real/m.gguf', None))
        json.dumps(d)

    def test_sem_controle_e_sem_motor(self):
        open(f'{self.p}/proc/{PID}/environ', 'w').write('A=1\0')
        d = carga.r_estado(None, {})
        self.assertEqual((d['controle'], d['pasta']), (None, False))
        self.recusa(lambda: carga.r_camadas(None, {'camadas': 44}), 'does not have memory control')
        with patch.object(srv, 'sessao', lambda: pv.fim('No engine')):
            d = carga.r_estado(None, {})
        self.assertEqual((d['motor'], d['erro']), (None, 'No engine'))

    def test_aplica(self):
        self.motor()
        for ruim in (41, 49, 'x', None):
            self.recusa(lambda: carga.r_camadas(None, {'camadas': ruim}), 'Invalid' if ruim in ('x', None) else 'between 42 and 48')
        carga.r_camadas(None, {'camadas': 44})
        self.espera()
        u = carga.r_estado(None, {})['ultima']
        self.assertEqual((u['de'], u['para'], u['vram']), (48, 44, -sum(CAM[c] for c in (44, 45, 46, 47))))
        self.assertGreater(u['seg'], 0)

    def test_motor_recusa(self):
        m = self.motor(cheia_em=45)
        carga.r_camadas(None, {'camadas': 43})
        self.espera()
        carga.r_camadas(None, {'camadas': 48})
        self.espera(erro='not enough free VRAM')
        self.assertEqual(m.tem, 45)

    def test_reserva_ocupada(self):
        self.motor()
        f = trabalho.pegar('Nomes', 'measuring')
        try:
            for fn in (lambda: carga.r_camadas(None, {'camadas': 44}), lambda: carga.r_medir(None, {})):
                with patch.object(carga, '_api', lambda s: ''):
                    self.recusa(fn, f"The weights are in use by Nomes (measuring) since {f['hora']}.")
        finally:
            trabalho.soltar(f)

    def test_interruptor(self):
        self.recusa(lambda: carga.r_motor(None, {'ligar': 1}), 'motor.json')
        carga._salva(self.p + '/carga/motor.json', {'ligar': ['touch', self.p + '/ligou'], 'desligar': ['sh', '-c', 'echo broke >&2; exit 3'], 'aviso': 'restarts'})
        self.assertEqual(carga.r_estado(None, {})['interruptor'], {'aviso': 'restarts', 'ligado': True})
        carga.r_motor(None, {'ligar': 1})
        self.espera()
        self.assertTrue(os.path.exists(self.p + '/ligou'))
        carga.r_motor(None, {'ligar': 0})
        self.espera(erro='broke')

    def test_medidas(self):
        textos = iter(['some text', 'some text', 'other'])
        with patch.object(carga, '_api', lambda s: ''), patch.object(carga, '_gera', lambda api: (time.sleep(.002), next(textos), 200, 54.1)[1:]):
            for _ in range(3):
                carga.r_medir(None, {})
                self.espera()
        m = carga.r_estado(None, {})['medidas']
        self.assertEqual([x['igual'] for x in m], [None, True, False])
        self.assertEqual((m[0]['camadas'], m[0]['toks'], m[0]['vram']), (48, 54.1, 70 << 30))
        carga.r_medidas_apagar(None, {'id': m[0]['id']})
        carga.r_medidas_apagar(None, {'id': m[1]['id']})
        self.assertEqual([x['igual'] for x in carga._medidas()], [None])              # the reference becomes the first one left
        carga.r_medidas_apagar(None, {'tudo': 1})
        self.assertEqual(carga._medidas(), [])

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
        api = carga._api(self.s)
        self.assertEqual(carga._gera(api), ('oi', 200, 49.0))
        with patch.object(carga, 'time', type('R', (), {'time': iter([10., 10.5]).__next__})):
            self.assertEqual(carga._gera(api)[2], 400)  # no timings: tokens over the clock
        self.assertEqual((pedidos[0]['temperature'], pedidos[0]['seed'], pedidos[0]['max_tokens']), (0, 7, 200))


class Especialistas(Base):
    def test_grava_guarda_apaga(self):
        self.recusa(lambda: carga.r_guardar(None, {'nome': 'x'}), 'There is no recording')
        m = self.motor()
        carga.r_gravar(None, {'ligar': 1})
        d = carga.r_estado(None, {})
        self.assertEqual(d['controle']['trace'], 'on')
        self.assertGreater(d['controle']['trace_records'], 0)
        self.recusa(lambda: carga.r_guardar(None, {'nome': ' / '}), 'Give it a name')
        self.assertEqual(carga.r_guardar(None, {'nome': '../meu uso'})['nome'], 'meu_uso')
        r = self.p + '/carga/rastros/'
        self.assertEqual((os.path.getsize(r + 'meu_uso.bin'), os.path.exists(r + 'meu_uso.bin.passes'), carga._arquivos_traco(self.ctl)), (os.path.getsize(r + 'meu_uso.bin'), True, []))
        self.assertEqual((m.grava, m.reg * 40), (False, os.path.getsize(r + 'meu_uso.bin')))            # saving stopped the recording on its own
        info = carga._le(r + 'meu_uso.info.json')
        self.assertEqual(info['expert_bytes'], 256 * 64 // 256 * 144)
        carga.r_gravar(None, {'ligar': 1})
        carga.r_gravar(None, {'ligar': 0})
        self.assertEqual(carga.r_guardar(None, {'nome': 'meu uso'})['nome'], 'meu_uso-2')     # does not overwrite
        carga.r_rastro_apagar(None, {'nome': 'meu_uso'})
        self.assertEqual([x['nome'] for x in carga._lista_rastros()], ['meu_uso-2'])
        self.assertEqual(sorted(os.listdir(r)), ['meu_uso-2.bin', 'meu_uso-2.bin.passes', 'meu_uso-2.info.json'])

    def test_motor_sem_gravacao(self):
        with patch.object(carga.time, 'time', iter(range(0, 1000, 4)).__next__):
            self.recusa(lambda: carga.r_gravar(None, {'ligar': 1}), 'may not have that feature')

    def test_analise(self):
        os.makedirs(self.p + '/carga/rastros')
        arq = self.p + '/carga/rastros/uso.bin'
        rastro_sintetico(arq)
        carga._salva(arq[:-4] + '.info.json', {'expert_bytes': 1000})
        self.recusa(lambda: carga.r_rastro(None, {'nome': 'uso'}), 'has not been analyzed yet')
        self.recusa(lambda: carga.r_analisar(None, {'nome': 'nada'}), 'not found')
        self.recusa(lambda: carga.r_analisar(None, {'nome': 'uso', 'tamanhos': '32 abc'}), 'Invalid')
        self.recusa(lambda: carga.r_analisar(None, {'nome': 'uso', 'tamanhos': '0'}), 'must be positive')
        f = trabalho.pegar('Nomes')                                                   # analysis is only math: it runs while the weights are busy
        segue, analisar = threading.Event(), carga._analisar
        try:
            with patch.object(carga, '_analisar', lambda *a: (segue.wait(120), analisar(*a))):
                carga.r_analisar(None, {'nome': 'uso', 'tamanhos': '4, 8', 'ms': '0.5'})
                self.recusa(lambda: carga.r_analisar(None, {'nome': 'uso'}), 'already running')
                segue.set()
                self.ate(lambda: not carga.JOB_ANALISE['rodando'])
        finally:
            trabalho.soltar(f)
        self.assertEqual(carga.JOB_ANALISE['erro'], '')
        d = carga.r_rastro(None, {'nome': 'uso'})
        self.assertEqual(d['pedido']['cache_sizes'], [4, 8])
        for k in ('tokens', 'requests', 'layers', 'experts', 'top_k', 'concentration', 'cache', 'measured', 'estimated'):
            self.assertIn(k, d['dados'])
        self.assertEqual((d['dados']['layers'], d['dados']['experts'], d['dados']['top_k'], d['dados']['expert_bytes']), (2, 32, 4, 1000))
        self.assertEqual([c['experts_per_layer'] for c in d['dados']['cache']], [4, 8])
        self.assertIn('read_ms_per_token', d['dados']['cache'][0]['rules']['lru'])


    def test_nome_repetido_e_longo(self):
        os.makedirs(self.p + '/carga/rastros')
        for n in ('a' * 60, 'b' * 59):
            vistos = []
            for _ in range(11):
                nome = carga._livre_nome(carga._nome(n))
                open(f'{self.p}/carga/rastros/{nome}.bin', 'w').write(nome)
                vistos.append(nome)
            self.assertEqual(len(set(vistos)), 11)
            for nome in vistos:                                                        # the name comes back unchanged through the UI
                self.assertEqual(open(carga._rastro({'nome': nome})).read(), nome)

    def test_guardar_nao_perde_a_origem(self):
        self.motor()
        carga.r_gravar(None, {'ligar': 1})
        carga.r_gravar(None, {'ligar': '0'})                                           # from the address bar: '0' means no
        fontes = carga._arquivos_traco(self.ctl)
        with patch.object(carga.os, 'statvfs', lambda x: type('V', (), {'f_bavail': 0, 'f_frsize': 1})()):
            self.recusa(lambda: carga.r_guardar(None, {'nome': 'x'}), 'Not enough disk space')
        with patch.object(carga.shutil, 'copyfile', side_effect=OSError(5, 'disk error')), self.assertRaises(OSError):
            carga.r_guardar(None, {'nome': 'x'})
        self.assertEqual((carga._arquivos_traco(self.ctl), os.listdir(self.p + '/carga/rastros')), (fontes, []))
        carga.r_guardar(None, {'descartar': 1})
        self.assertEqual(carga._arquivos_traco(self.ctl), [])

    def test_rotulos_de_cada_gravacao(self):
        self.motor()
        for nome, rot in (('um', {'0': 'math'}), ('dois', None)):
            rastro_sintetico(self.ctl + '/trace.bin')
            if rot:
                carga._salva(self.ctl + '/labels.json', rot)
            carga.r_guardar(None, {'nome': nome})
            self.assertFalse(os.path.exists(self.ctl + '/labels.json'))
            carga.r_analisar(None, {'nome': nome, 'tamanhos': '8'})
            self.espera(carga.JOB_ANALISE)
            self.assertEqual(carga.JOB_ANALISE['nome'], nome)
            d = carga.r_rastro(None, {'nome': nome})['dados']
            self.assertEqual((d['labelled'], list(d['groups'])), (bool(rot), ['math'] if rot else ['request 0']))
        carga.r_rastro_apagar(None, {'nome': 'um'})
        self.assertFalse([x for x in os.listdir(self.p + '/carga/rastros') if x.startswith('um')])

    def test_interruptor_guarda_a_gravacao(self):
        m = self.motor()
        carga._salva(self.p + '/carga/motor.json', {'ligar': ['true'], 'desligar': ['false']})
        carga.r_gravar(None, {'ligar': 1})
        carga.r_motor(None, {'ligar': '0'})
        self.espera(erro='failed')
        self.assertEqual((m.grava, open(self.ctl + '/trace').read().strip(), [x['nome'][:18] for x in carga._lista_rastros()]), (False, '0', ['saved_at_desligar_']))
        self.assertIn('was saved as saved_at_desligar_', carga.RESULTADO['texto'])
        self.assertIn('desligar', self.diario[-1]['evento'])
        self.diario.clear()
        f = trabalho.pegar('Nomes')
        self.recusa(lambda: carga.r_motor(None, {'ligar': 1}), 'in use by Nomes')
        trabalho.soltar(f)
        self.assertEqual(self.diario, [])                                              # a refusal does not go to the log

    def test_so_rastro_e_parada_sozinha(self):
        """GUFO_RESIDENCY_MOVABLE=0: min equal to max and no layer line at all."""
        open(self.ctl + '/status', 'w').write('target 48\napplied 48\nmin 48\nmax 48\nerror \ntrace off\ntrace_records 9\ntrace_bytes 360\n')
        open(self.ctl + '/trace', 'w').write('1\n')
        d = carga.r_estado(None, {})
        self.assertEqual((d['controle']['camadas'], d['controle']['min'], d['parou_sozinha'], d['cegas'], d.get('erro')), ([], 48, True, 0, None))

    def test_disco_de_esqueleto(self):
        """The skeleton file is all holes: the read that is measured must be the one of the real model."""
        e = Esqueleto('test_cria')
        e.__dict__.update(p=self.p, raiz=self.raiz, ctl=self.ctl, bytes=self.bytes, s=self.s)
        with patch.object(srv, 'sessao', lambda: e.s):
            e.cria()
            e.sobe()
            import expert_usage
            with patch.object(expert_usage, 'measure_disk', lambda a, n: (self.assertEqual(a, os.path.realpath(self.p + '/real/m.gguf')), 1.25)[1]):
                self.assertEqual(carga.r_disco(None, {})['ms'], 1.25)


class CamadasFalhas(Base):
    def test_erro_antigo_nao_conta_e_o_novo_volta_o_pedido(self):
        m = self.motor(cheia_em=45)
        m.erro_fixo = True
        with patch.object(Motor, 'escreve', autospec=True, side_effect=ESCREVE_COM_AVISO):
            self.ate(lambda: 'expert trace' in carga.r_estado(None, {})['controle']['error'])
            carga.r_camadas(None, {'camadas': 44})
            self.espera()
        carga.r_camadas(None, {'camadas': 48})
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
        with patch.object(carga, '_status', lambda p: st(atual[0])), patch.object(carga.time, 'sleep', dorme), patch.object(carga.time, 'time', lambda: agora[0]):
            carga._aplicar(PID, '1', self.ctl, 42)
        self.assertEqual(carga.ULTIMA['para'], 42)

    def test_motor_morre_no_meio(self):
        os.remove(f'{self.p}/proc/{PID}/stat')
        t0 = time.monotonic()
        carga.r_camadas(None, {'camadas': 44})
        self.espera(erro='went down')
        self.assertLess(time.monotonic() - t0, 60)                                   # well before the 2 minutes of a silent engine

    def test_status_pela_metade(self):
        for t in ('', 'target 48\napp', 'target 48\napplied 48\nmin 42\nmax 48\nlayer 42 vram', 'target x\napplied 1\nmin 1\nmax 1\n'):
            open(self.ctl + '/status', 'w').write(t)
            d = carga.r_estado(None, {})
            self.assertEqual((d['controle'], d.get('erro'), d['motor']), (None, None, 'm.gguf'))

    def test_sem_placa(self):
        shutil.rmtree(self.p + '/drm')
        self.motor(usado=None)
        carga.r_camadas(None, {'camadas': 44})
        self.espera()
        self.assertIsNone(carga.r_estado(None, {})['ultima']['vram'])

    def test_medir_so_o_motor_escolhido(self):
        import socket
        with socket.socket() as k:
            k.bind(('127.0.0.1', 0))
            self.s.porta = k.getsockname()[1]
            with patch.object(carga, '_gera', side_effect=AssertionError):
                self.recusa(lambda: carga.r_medir(None, {}), f'did not answer on port {self.s.porta}')
        livre = []
        with patch.object(carga.urllib.request, 'urlopen', side_effect=lambda *a, **k: livre.append(not srv.TRAVA.locked()) or (_ for _ in ()).throw(OSError())):
            self.recusa(lambda: carga.r_medir(None, {}), 'did not answer')
        self.assertEqual(livre, [True])

    def test_medida_marca_mudanca_e_compara_por_modelo(self):
        m = self.motor()

        def gera(api):
            m.pasta and open(self.ctl + '/layers', 'w').write('47')
            self.ate(lambda: carga._status(self.ctl)['applied'] == 47)
            return 'x', 200, 50.
        with patch.object(carga, '_api', lambda s: ''), patch.object(carga, '_gera', gera):
            carga.r_medir(None, {})
            self.espera()
        x = carga._medidas()[0]
        self.assertEqual((x['mudou'], x['camadas'], x['arquivo']), (True, 47, os.path.realpath(self.p + '/real/m.gguf')))
        carga._salva(self.p + '/carga/medidas.json', [{'id': str(i), 'arquivo': a, 'sha': h} for i, (a, h) in enumerate((('A', 1), ('B', 2), ('A', 1), ('B', 1)))])
        self.assertEqual([x['igual'] for x in carga._medidas()], [None, None, True, False])

    def test_camada_movel_fora_de_vista(self):
        open(self.ctl + '/status', 'w').write('target 4\napplied 4\nmin 3\nmax 4\nerror \nlayer 3 vram 9 ram 0\n')
        self.assertEqual(carga.r_estado(None, {})['cegas'], 0)
        del self.s.ende['blk.3.ffn_down_exps.weight']
        self.assertEqual(carga.r_estado(None, {})['cegas'], 1)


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


class Esqueleto(Base):
    def cria(self, reais=None):
        c = carga.r_convertidos(None, {'limite_mb': 1}) if reais is None else None
        r = carga.r_criar(None, {'real': self.p + '/real/m.gguf', 'pasta': self.p + '/esq', 'limite_mb': 1, 'reais': reais if c is None else '\n'.join(c['reais'])})
        self.espera(carga.JOB_CRIAR)
        return c, r

    def sobe(self, inicio='2'):
        """The engine becomes one that loaded the skeleton, which it sees at /esq."""
        nasce(self.p, inicio)
        alvo = self.raiz + '/esq'
        if not os.path.exists(alvo):
            os.symlink(self.p + '/esq', alvo)
        self.s = Sessao(self.raiz, '/esq/m.gguf', self.p + '/estado.json', self.p + '/mem', inicio=inicio)
        carga.ajustar(self.s)
        return self.s

    def na_gpu(self, n):
        return self.s.mem.ler(self.s.ende[n], self.s.tensores[n]['bytes'])

    def test_cria(self):
        c, r = self.cria()
        self.assertEqual((c['reais'], c['arquivo']), ([f'blk.{i}.attn_gate.weight' for i in range(4)], ['per_layer_token_embd.weight']))
        a, b, m = self.p + '/real/m.gguf', self.p + '/esq/m.gguf', carga._le(self.p + '/esq/m.esqueleto.json')
        t, e = pv.ler_gguf(a), pv.ler_gguf(b)
        self.assertEqual(os.path.getsize(a), os.path.getsize(b))
        self.assertEqual([(n, x['pos'], x['bytes'], x['tipo']) for n, x in t.items()], [(n, x['pos'], x['bytes'], x['tipo']) for n, x in e.items()])
        self.assertEqual(set(m['vazios']), {'token_embd.weight', 'per_layer_token_embd.weight', *(f'blk.{i}.ffn_down_exps.weight' for i in range(4))})
        for n in t:
            x = pv.amostra_disco(e[n], 0, e[n]['bytes'])
            self.assertEqual(x, carga.marca(n) + bytes(len(x) - 32) if n in m['vazios'] else self.bytes[n][2], n)
        disco = os.stat(b).st_blocks * 512
        self.assertLess(disco, os.path.getsize(a) - sum(m['vazios'].values()) + 8192 * (len(m['vazios']) + 4))    # really sparse
        self.assertLessEqual(disco, r['mb'] * 2**20 + 65536)
        self.assertEqual((m['real'], m['versao'], m['reais']), ([a], carga.VERSAO, c['reais']))

    def test_recusas_ao_criar(self):
        q = {'real': self.p + '/real/m.gguf', 'pasta': self.p + '/esq', 'limite_mb': 1}
        for muda, frase in (({'real': '/nao/existe.gguf'}, 'not found'), ({'pasta': 'x'}, 'full path'), ({'pasta': self.p + '/real'}, 'of the real model itself'),
                            ({'reais': 'blk.99.x'}, 'Does not exist in this model: blk.99.x'), ({'limite_mb': 0.00001}, 'must be positive'), ({'limite_mb': 9999}, 'No tensor')):
            self.recusa(lambda: carga.r_criar(None, dict(q, **muda)), frase)
        v = os.statvfs(self.p)
        with patch.object(carga.os, 'statvfs', lambda x: type('V', (), {'f_bavail': 10, 'f_frsize': v.f_frsize})()):
            self.recusa(lambda: carga.r_criar(None, q), 'Not enough disk space')
        self.assertFalse(os.path.exists(self.p + '/esq'))

    def test_convertidos_com_camada_movel(self):
        """A layer that can go to RAM and does not show up on the GPU does not count as converted, except for a type that is converted in all of them."""
        open(self.ctl + '/status', 'w').write('target 4\napplied 3\nmin 3\nmax 4\nerror \nlayer 3 vram 0 ram 9\n')
        del self.s.ende['blk.3.ffn_down_exps.weight']
        self.assertEqual(carga.r_convertidos(None, {})['reais'], [f'blk.{i}.attn_gate.weight' for i in range(4)])

    def test_puxa_e_esvazia(self):
        self.recusa(lambda: carga.r_puxar(None, {'tudo': 1}), 'did not load a skeleton')
        self.cria()
        s = self.sobe()
        d = carga.r_estado(None, {})['esqueleto']
        self.assertEqual((d['cheias'], d['total'], d['camadas'], d['convertidos'], d['verdade'], d['verdade_n']), (0, 6, 4, 0, {'attn_gate': [0, 1, 2, 3]}, [4, 5]))
        self.assertEqual(d['tipos'], {'ffn_down_exps': {i: False for i in range(4)}})
        self.recusa(lambda: carga.r_puxar(None, {}), 'Say what')
        self.recusa(lambda: carga.r_puxar(None, {'de': 7}), 'No part')
        self.assertEqual((carga.r_esvaziar(None, {'tudo': 1})['pecas'], troca.JOB['rodando']), (0, False))
        carga.r_puxar(None, {'de': '1', 'ate': '2'})
        self.espera()
        for i in range(4):
            n = f'blk.{i}.ffn_down_exps.weight'
            self.assertEqual(self.na_gpu(n), self.bytes[n][2] if i in (1, 2) else carga.marca(n) + bytes(s.tensores[n]['bytes'] - 32))
        self.assertEqual((s.est['editados'], pv.difere(s, 'blk.1.ffn_down_exps.weight')), ({}, 0))      # the original of a pulled part is the real GGUF
        # panel restarted: same engine, new session, the state comes from the per-process file
        s = self.sobe()
        d = carga.r_estado(None, {})['esqueleto']
        self.assertEqual((d['tipos']['ffn_down_exps'], pv.difere(s, 'blk.2.ffn_down_exps.weight')), ({0: False, 1: True, 2: True, 3: False}, 0))
        carga.r_esvaziar(None, {'tipo': 'ffn_down_exps', 'de': 2})
        self.espera()
        self.assertEqual(self.na_gpu('blk.2.ffn_down_exps.weight')[:32], carga.marca('blk.2.ffn_down_exps.weight'))
        self.assertFalse(any(self.na_gpu('blk.2.ffn_down_exps.weight')[32:]))
        # everything, including the tensor that lives in the file
        antes = os.stat(self.p + '/esq/m.gguf').st_blocks
        carga.r_puxar(None, {'tudo': 1})
        self.espera()
        e = pv.ler_gguf(self.p + '/esq/m.gguf')['per_layer_token_embd.weight']
        self.assertEqual(pv.amostra_disco(e, 0, e['bytes']), self.bytes['per_layer_token_embd.weight'][2])
        self.assertEqual(carga.r_estado(None, {})['esqueleto']['cheias'], 6)
        self.assertGreater(os.stat(self.p + '/esq/m.gguf').st_blocks, antes)
        self.assertIn('parts: ', carga.RESULTADO['texto'])
        self.assertEqual(carga.r_puxar(None, {'tudo': 1})['pecas'], 0)
        self.assertIn('already full', carga.RESULTADO['texto'])
        # engine reloaded: what is on the GPU comes back empty; what lives in the file is still full
        self.sobe(inicio='3')
        d = carga.r_estado(None, {})['esqueleto']
        self.assertEqual((d['cheias'], [x[1] for x in d['soltos'] if not x[3]]), (1, [True]))
        carga.r_esvaziar(None, {'tipo': 'per_layer_token_embd.weight'})
        self.espera()
        self.assertEqual(pv.amostra_disco(e, 0, 64), carga.marca('per_layer_token_embd.weight') + bytes(32))
        self.assertLessEqual(os.stat(self.p + '/esq/m.gguf').st_blocks, antes + 16)      # the hole gives the space back

    def test_edicao_e_desfazer(self):
        self.cria()
        s, n = self.sobe(), 'blk.0.ffn_down_exps.weight'
        carga.r_puxar(None, {'de': 0})
        self.espera()
        s.mem.gravar(s.ende[n] + 288, b'\1' * 144)
        posse.tomar(s, 'Editor', n)
        s.marcar(n, 'edicao')
        srv.HIST.append({'desc': 'x', 'partes': [(s.ende[n] + 288, b'\2' * 144)], 'bytes': 144, 'estourou': False, 'hora': '', 'posse': {}})
        srv.HIST.append({'desc': 'y', 'partes': [(s.ende['token_embd.weight'], b'\2')], 'bytes': 1, 'estourou': False, 'hora': '', 'posse': {}})
        self.assertEqual(carga.r_estado(None, {})['esqueleto']['editadas'], [[0, 'ffn_down_exps', 'Editor']])
        carga.r_puxar(None, {'de': 0})                                                 # full, but edited: goes back to the real one
        self.espera()
        self.assertEqual((self.na_gpu(n), s.est['editados'], posse.livro(s)), (self.bytes[n][2], {}, {}))
        self.assertEqual([o['desc'] for o in srv.HIST], ['y'])
        s.mem.gravar(s.ende[n] + 288, b'\1' * 144)
        s.marcar(n, 'edicao')
        posse.restaurar(s, n)                                                          # Restore in the Editor brings the weight back, not the empty part
        self.assertEqual(self.na_gpu(n), self.bytes[n][2])

    def test_falha_no_meio(self):
        self.cria()
        s, n = self.sobe(), 'token_embd.weight'
        velho = s.mem.gravar
        s.mem.gravar = lambda e, d: velho(e, d[:1000]) or pv.fim('crashed')
        carga.r_puxar(None, {'tipo': n})
        self.espera(erro='crashed')
        self.assertEqual((self.na_gpu(n)[:32], n in s.est['editados'], carga._cheios(s)[n]), (carga.marca(n), True, False))
        s.mem.gravar = velho
        carga.r_puxar(None, {'tipo': n})
        self.espera()
        self.assertEqual((self.na_gpu(n), s.est['editados']), (self.bytes[n][2], {}))

    def test_porta_fechada_do_comeco_ao_fim(self):
        """During the job there is always a part in 'editados': that is how the panel's window knows it cannot reopen."""
        self.cria()
        s, vistos = self.sobe(), []
        velho = s.mem.gravar
        s.mem.gravar = lambda e, d: vistos.append(len(s.est['editados'])) or velho(e, d)
        carga.r_puxar(None, {'tudo': 1})
        self.espera()
        self.assertEqual((sorted(vistos), min(vistos) > 0, s.est['editados']), (vistos, True, {}))

    def test_reserva_e_motor_trocado(self):
        self.cria()
        s = self.sobe()
        f = trabalho.pegar('Poda', 'turning pruning on or off')
        for r in (carga.r_puxar, carga.r_esvaziar):
            self.recusa(lambda: r(None, {'tudo': 1}) if r is carga.r_puxar else carga._pedido({'tudo': 1}, True), f"The weights are in use by Poda (turning pruning on or off) since {f['hora']}.")
        trabalho.soltar(f)
        self.assertEqual(self.na_gpu('token_embd.weight')[:32], carga.marca('token_embd.weight'))
        with self.assertRaises(SystemExit) as c:
            carga._Trabalho(PID, 'outro', ['token_embd.weight'], True).roda()
        self.assertIn('changed in the middle', c.exception.msg)
        self.assertEqual(self.na_gpu('token_embd.weight')[:32], carga.marca('token_embd.weight'))

    def test_sem_o_modelo_de_verdade(self):
        self.cria()
        self.sobe()
        carga.r_puxar(None, {'de': 0})
        self.espera()
        os.rename(self.p + '/real', self.p + '/sumiu')
        s, n = self.sobe(), 'blk.0.ffn_down_exps.weight'                               # the panel still opens
        d = carga.r_estado(None, {})
        self.assertIn('Could not find the real model', d['erro_esqueleto'])
        for f in (pv.restaurar, posse.restaurar):                                      # restoring fails before it writes
            with self.assertRaisesRegex(OSError, 'is not reachable'):
                f(s, n)
        self.assertEqual(self.na_gpu(n), self.bytes[n][2])
        self.recusa(lambda: carga.r_puxar(None, {'tudo': 1}), 'Could not find the real model')
        os.rename(self.p + '/sumiu', self.p + '/real')
        self.assertEqual((carga.r_estado(None, {})['erro_esqueleto'], pv.difere(s, n)), ('', 0))       # it came back: works again, without a restart

    def test_destino_nunca_e_modelo_de_verdade(self):
        """A folder with another real model and the record of a skeleton of another name: nothing there may be replaced."""
        self.cria()
        faz_gguf(self.p + '/esq/outro.gguf', self.bytes)
        faz_gguf(self.p + '/real/outro.gguf', self.bytes)
        q = {'real': self.p + '/real/outro.gguf', 'pasta': self.p + '/esq'}
        self.recusa(lambda: carga.r_criar(None, q), 'is not a skeleton')
        os.remove(self.p + '/esq/outro.gguf')
        os.link(self.p + '/real/outro.gguf', self.p + '/esq/outro.gguf')               # the same file under another name
        self.recusa(lambda: carga.r_criar(None, q), 'of the real model itself')
        shutil.copyfile(self.p + '/real/m.gguf', self.p + '/esq/m.gguf')               # recorded, but someone put the whole model in its place
        self.recusa(lambda: carga.r_criar(None, dict(q, real=self.p + '/real/m.gguf')), 'is not a skeleton')
        os.symlink(self.p + '/real', self.p + '/atalho')
        self.recusa(lambda: carga.r_criar(None, dict(q, pasta=self.p + '/atalho')), 'of the real model itself')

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
        with patch.object(carga.os, 'replace', cai):
            carga.r_criar(None, q)
            self.espera(carga.JOB_CRIAR, erro='crashed')
        self.assertEqual(sorted(os.listdir(self.p + '/esq')), ['m.esqueleto.json', 'm.gguf'])
        carga.r_criar(None, q)
        self.espera(carga.JOB_CRIAR)
        self.assertEqual((sorted(os.listdir(self.p + '/esq')), open(self.p + '/esq/m.esqueleto.json').read()), (['m.esqueleto.json', 'm.gguf', 'n.esqueleto.json', 'n.gguf'], um))

    def test_esqueleto_nao_serve_de_modelo(self):
        self.cria()
        self.recusa(lambda: carga.r_criar(None, {'real': self.p + '/esq/m.gguf', 'pasta': self.p + '/esq2'}), 'is a skeleton, not the real model')

    def test_cabecalho_de_outro_tamanho(self):
        """The real GGUF gains a small tensor at the front after the skeleton is ready: the positions shift, and the original shifts along."""
        self.cria()
        s, n = self.sobe(), 'blk.1.ffn_down_exps.weight'
        faz_gguf(self.p + '/real/m.gguf', dict({'zz_novo_tensor_na_frente': ([256], 'F32', bytes(1024))}, **self.bytes))
        carga.r_puxar(None, {'de': 1})
        self.espera()
        t = s.tensores[n]
        self.assertNotEqual(t['pos'], t['esq'][1])
        self.assertEqual((self.na_gpu(n), pv.difere(s, n)), (self.bytes[n][2], 0))
        s.mem.gravar(s.ende[n], bytes(64))
        s.marcar(n, 'edicao')
        posse.restaurar(s, n)
        self.assertEqual(self.na_gpu(n), self.bytes[n][2])
        carga.r_esvaziar(None, {'de': 1})
        self.espera()
        self.assertEqual(((t['arq'], t['pos']), pv.difere(s, n)), (t['esq'], 0))
        outro = dict(self.bytes)
        outro[n] = ([128, 128, 128], *outro[n][1:])                                    # same size in bytes, another shape
        faz_gguf(self.p + '/real/m.gguf', outro)
        self.sobe()
        self.recusa(lambda: carga.r_puxar(None, {'tudo': 1}), 'does not match')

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
                    t = threading.Thread(target=lambda: entrou.append(carga.r_estado(None, {})['job']['rodando']), daemon=True)
                    t.start()
                    t.join(120)
        velho = s.mem.gravar
        s.mem.gravar = lambda e, d: presos.append((len(d), trava.locked())) or velho(e, d)
        with patch.object(carga, 'PED', 100_000), patch.object(srv, 'TRAVA', Trava()):
            carga.r_puxar(None, {'de': 0})
            self.espera()
        n = self.bytes['blk.0.ffn_down_exps.weight'][2]
        self.assertEqual((sum(x for x, _ in presos), len(presos), max(x for x, _ in presos), all(p for _, p in presos)), (len(n), -(-(len(n) - 32) // 100_000) + 1, 100_000, True))
        self.assertEqual(entrou, [True] * len(presos))                                 # another request gets in between one chunk and the next
        self.assertEqual((self.na_gpu('blk.0.ffn_down_exps.weight'), troca.JOB['pct'] > 98), (n, True))

    def test_motor_trocado_no_meio_limpa_a_sessao_antiga(self):
        self.cria()
        s = self.sobe()
        outro = Sessao(self.raiz, '/modelos/m.gguf', self.p + '/outro.json', self.p + '/outra_mem', inicio='9')
        outro.pid = 77
        velho, vistas = s.mem.gravar, []

        def grava(e, d):
            velho(e, d)
            vistas.append(e)
            if len(vistas) == 3:                                                       # second part halfway through: the owner picks another process
                self.s = outro
        s.mem.gravar = grava
        carga.r_puxar(None, {'tipo': 'ffn_down_exps'})
        self.espera(erro='changed in the middle')
        est = json.load(open(self.p + '/estado.json'))
        self.assertEqual((list(est['editados']), [est['carga'][f'blk.{i}.ffn_down_exps.weight'] for i in range(4)]), (['blk.1.ffn_down_exps.weight'], [True, False, False, False]))
        self.s = self.sobe()                                                           # back: the half-done part is empty and can be emptied for good
        carga.r_esvaziar(None, {'de': 1})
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
        with patch.object(carga, 'PED', 300_000), patch.object(carga.os, 'pwrite', pwrite):
            carga.r_puxar(None, {'tipo': n})
            self.espera(erro='disk full')
        self.assertLessEqual(blocos(), antes + 16)
        # panel crash halfway: the mark stayed, the bytes too; emptying finds them and gives them back
        arq, pos = carga._original(s, n)
        with open(self.p + '/esq/m.gguf', 'r+b') as f:
            f.seek(pos + 32)
            f.write(b'z' * 1_000_000)
        self.assertGreater(blocos(), antes + 1000)
        self.assertEqual(carga.r_esvaziar(None, {'tipo': n})['pecas'], 1)
        self.espera()
        self.assertLessEqual(blocos(), antes + 16)

    def test_recriado_com_motor_no_ar(self):
        self.cria()
        self.sobe()
        ino = os.stat(self.p + '/esq/m.gguf').st_ino
        linha = lambda i, x='': open(f'{self.p}/proc/{PID}/maps', 'w').write(f'7f00-7f99 r--p 00000000 08:01 {i}    /esq/m.gguf{x}\n')
        linha(ino)
        self.assertFalse(carga.r_estado(None, {})['esqueleto']['trocado'])
        carga.r_criar(None, {'real': self.p + '/real/m.gguf', 'pasta': self.p + '/esq', 'reais': []})
        self.espera(carga.JOB_CRIAR)
        self.assertIn('restart it', carga.JOB_CRIAR['passo'])
        linha(ino, ' (deleted)')
        self.assertTrue(carga.r_estado(None, {})['esqueleto']['trocado'])
        self.recusa(lambda: carga.r_puxar(None, {'tudo': 1}), 'Restart the engine')

    def test_real_estragado_nao_derruba_o_painel(self):
        self.cria()
        self.sobe()
        carga.r_puxar(None, {'de': 0})
        self.espera()
        with open(self.p + '/real/m.gguf', 'r+b') as f:
            f.truncate(100)
        s = self.sobe()
        d = carga.r_estado(None, {})
        self.assertTrue(d['erro_esqueleto'])
        self.assertEqual((d['esqueleto']['cheias'], d.get('erro')), (1, None))
        self.assertIsNotNone(srv.a_ler(s, {'t': 'token_embd.weight'}))                 # the other tabs keep working
        with patch.object(carga, '_esq', side_effect=RuntimeError('anything')):
            carga.ajustar(s)
        self.assertIn('anything', s.carga_erro)

    def test_convertida_fora_da_conta(self):
        """A skeleton made without the list: the ones the engine converted are not part of 'tudo' nor of the count."""
        self.cria(reais=[])
        self.sobe()
        for i in range(4):
            self.s.ende.pop(f'blk.{i}.attn_gate.weight')
            self.s.est.get('carga', {}).pop(f'blk.{i}.attn_gate.weight', None)
        d = carga.r_estado(None, {})['esqueleto']
        self.assertEqual((d['total'], d['convertidos'], 'attn_gate' in d['tipos']), (6, 4, False))
        self.assertEqual(carga.r_puxar(None, {'tudo': 1})['pecas'], 6)
        self.espera()
        self.assertEqual(carga.r_estado(None, {})['esqueleto']['cheias'], 6)

    def test_carregando(self):
        self.cria()
        self.sobe().est['carregando'] = True
        self.recusa(lambda: carga.r_puxar(None, {'tudo': 1}), 'still loading')

    def test_edicao_salva_no_modelo_inteiro(self):
        """Loading on a skeleton an edit made on the whole model: the full part takes it, the empty one is skipped and reported."""
        nomes = ['blk.0.ffn_down_exps.weight', 'blk.1.ffn_down_exps.weight']
        with patch.object(srv, 'EDICOES', self.p + '/edicoes'):
            for n in nomes:
                posse.tomar(self.s, 'Editor', n)
                self.s.mem.gravar(self.s.ende[n] + 1440, b'\7' * 144)
                self.s.marcar(n, 'edicao')
            srv.a_salvar(self.s, {'nome': 'e'})
            for n in nomes:
                posse.restaurar(self.s, n)
            self.cria()
            s = self.sobe()
            carga.r_puxar(None, {'de': 0})
            self.espera()
            self.assertEqual(srv.a_carregar(s, {'nome': 'e'}), {'tensores': 1, 'puladas': 1})
        b = self.bytes[nomes[0]][2]
        self.assertEqual(self.na_gpu(nomes[0]), b[:1440] + b'\7' * 144 + b[1584:])
        self.assertFalse(any(self.na_gpu(nomes[1])[32:]))


class Servidor(unittest.TestCase):
    def test_registro(self):
        with patch.object(carga, 'SRV', None), patch.object(srv, 'SEM_TRAVA', set()), patch.object(srv, 'SO_DONO', set()):
            carga.ligar(srv)
            self.assertEqual((srv.SEM_TRAVA, carga.SRV), (set(carga.rotas()), srv))
            livres = set(carga.rotas()) - srv.SO_DONO
        self.assertEqual(livres, {'carga_estado', 'carga_rastro', 'carga_disco', 'carga_convertidos'})
        for n, f in carga.rotas().items():
            self.assertIs(srv.ROTAS[n], f)

    def test_sessao_ajusta_antes_de_valer(self):
        nova = type('S', (), {'mem': type('M', (), {})(), 'pid': 5, 'inicio': '1', 'est': {}})()
        ses, vistas = {'s': None, 'pid': None}, []
        with patch.object(srv, 'SES', ses), patch.object(pv, 'achar_processo', lambda p=None: (5, '/m', '1')), patch.object(pv, 'Sessao', lambda pid, escrever: nova), \
                patch.object(carga, 'ajustar', lambda s: vistas.append((s, ses['s']))):
            self.assertIs(srv.sessao(), nova)
        self.assertEqual(vistas, [(nova, None)])

    def test_nada_desta_maquina(self):
        for a in ('carga.py', 'carga.html'):
            t = open(os.path.join(srv.AQUI, a), encoding='utf-8').read()
            for x in ('/home/', '/root/', '8091', '8198', '/etc/', 'docker', 'Qwen'):
                self.assertNotIn(x, t, a)


if __name__ == '__main__':
    unittest.main(warnings='ignore')
