"""Cage for the model while it edits itself (design of 21/12).

1. Exclusive window: while any weight differs from disk, only the weights server (root) can reach the model's port.
   It closes admissions, waits for in-flight requests to finish and only then writes. It reopens by itself once the weights match.
2. Owner key: routes that leave an edit switched on only with the key or from outside the machine (the owner's browser).
   Routes that edit for a moment only by the owner or from inside the cage.
3. Gate: the only way out of the cage. It forwards inference and a closed list of operations, with limits, and logs everything.
4. Session: the agent runs in a transient systemd service, unprivileged, without network, without the host's files, with a disposable scratch area.
"""
import http.client
import ipaddress
import json
import os
import secrets
import shutil
import socket
import socketserver
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler

import live_weights as pv

SRV = None
AQUI = os.path.dirname(os.path.abspath(__file__))
CHAVE_ARQ = '/etc/pesos-vivo/pesos-dono.chave'
REG = '/var/lib/pesos-gaiola'            # session logs: outside the cage
BASE = '/opt/pesos-gaiola'               # what goes into the cage, read-only
RUN = '/run/pesos-gaiola'
PORTA_MODELO = 8091
REGRA = ['OUTPUT', '-o', 'lo', '-p', 'tcp', '--dport', str(PORTA_MODELO), '--syn', '-m', 'owner', '!', '--uid-owner', '0',
         '-m', 'comment', '--comment', 'pesos-janela', '-j', 'REJECT', '--reject-with', 'tcp-reset']
JAN = {'fechada': False, 'desde': None, 'motivo': '', 'trava': threading.Lock()}
LOCAIS = set()
SES = {}                                 # cage session in progress (one at a time)

# what the cage may ask of the weights server
LEITURA = {'caminho_mapa', 'agent_sandbox_edicao', 'estado', 'tensores', 'ler', 'estat', 'diario', 'conceitos', 'conceito', 'perguntar', 'conceito_achar', 'agent_sandbox_estado',
           'agent_sandbox_amostra', 'agent_sandbox_cancelar', 'conhecer_caderno', 'conhecer_perfil', 'conhecer_variantes', 'conhecer_atlas', 'conhecer_sinal', 'grader_placar', 'grader_precedentes'}
PORQUE = {'conceito_bancada': ('objetivo', 'previsao', 'desisto_se'), 'conceito_ensaio': ('previsao', 'desisto_se'),
          'conhecer_desligar': ('hipotese', 'previsao', 'desisto_se'), 'caminho_pular': ('hipotese', 'previsao', 'desisto_se'),
          'caminho_posto': ('hipotese', 'previsao', 'desisto_se'), 'agent_sandbox_iniciar': ('hipotese', 'previsao', 'desisto_se'),
          'grader_confirmar': ('hipotese', 'previsao', 'desisto_se')}
TIPO = {'caminho_pular': 'pular', 'caminho_posto': 'posto', 'agent_sandbox_iniciar': 'triagem', 'grader_confirmar': 'confirmar'}   # require chance and precedentes
EDITA = {'caminho_pular': 60, 'caminho_posto': 60, 'conceito_bancada': 40, 'conceito_ensaio': 3, 'conhecer_desligar': 40, 'agent_sandbox_iniciar': 40, 'grader_confirmar': 2}     # route: how many per session
SO_DONO_A_MAIS = {'sandbox_iniciar', 'sandbox_parar', 'sandbox_dizer', 'janela_liberar', 'grader_controles', 'grader_preparar'}


# ---------------------------------------------------------------- exclusive window

def _ipt(acao):
    return subprocess.run(['iptables', '-w', acao] + REGRA, capture_output=True).returncode == 0


def _outros():
    """Open connections to the model's port that are not from this server (requests from other clients still in flight)."""
    r = subprocess.run(['ss', '-H', '-tnp', 'state', 'established', 'dst', '127.0.0.1', 'dport', '=', f':{PORTA_MODELO}'],
                       capture_output=True, text=True).stdout
    eu = f'pid={os.getpid()},'
    return [l.split('users:')[-1].strip() for l in r.splitlines() if 'users:' in l and eu not in l]


def fechar(motivo, espera=90):
    """Closes admissions and waits for in-flight requests. If they do not drain, gives up WITHOUT writing."""
    with JAN['trava']:
        if JAN['fechada']:
            return
        if not _ipt('-C') and not _ipt('-I'):
            pv.fim('Could not close the model port (iptables). Nothing was written.')
        t0 = time.time()
        while True:
            resto = _outros()
            if not resto:
                break
            if time.time() - t0 > espera:
                _ipt('-D')
                pv.fim(f'The model is answering another client ({resto[0][:60]}). Waited {espera} s and nothing was written. Try again.')
            time.sleep(0.3)
        JAN.update(fechada=True, desde=time.time(), motivo=motivo)
        SRV._diario(evento='window: closed', motivo=motivo, esperou=round(time.time() - t0, 1))


def _vigia():
    """Reopens when the weights match the disk and nothing is in progress. If an edit is left over, the port stays closed."""
    while True:
        time.sleep(1.5)
        try:
            if not JAN['fechada']:
                if _ipt('-C') and _limpo():                  # rule left over from a crash, with the weights already matching
                    _ipt('-D')
                continue
            if _limpo() and JAN['trava'].acquire(blocking=False):
                try:
                    while _ipt('-C'):
                        _ipt('-D')
                    SRV._diario(evento='window: reopened', fechada_por=round(time.time() - JAN['desde'], 1))
                    JAN.update(fechada=False, desde=None, motivo='')
                finally:
                    JAN['trava'].release()
        except BaseException:
            pass


def _limpo():
    s = SRV.SES.get('s')
    import measurements
    return (s is not None and not getattr(SRV, 'DEPURANDO', False) and not s.est['editados'] and not SRV.ENSAIO['info'] and not os.path.exists(measurements._arq('andamento.json')))


def estado_janela():
    return {'fechada': JAN['fechada'] or _ipt('-C'), 'motivo': JAN['motivo'],
            'ha': round(time.time() - JAN['desde']) if JAN['desde'] else None}


# ---------------------------------------------------------------- owner key

def _chave():
    try:
        return open(CHAVE_ARQ).read().strip()
    except OSError:
        return None


def autoriza(nome, q, ip, cabecalhos):
    """None if allowed; otherwise the refusal text. Requests that arrive through the gate do not pass through here."""
    chave = _chave()                                             # without a key on disk (or with an empty one), nobody becomes owner through it
    dono = (bool(chave) and cabecalhos.get('X-Pesos-Dono') == chave) or ip not in LOCAIS
    if dono:
        return None
    if nome in SRV.SO_DONO or nome in SO_DONO_A_MAIS:
        return 'This operation is owner-only: through the UI, from another computer on the network, or with the key.'
    if nome in EDITA and (nome != 'agent_sandbox_iniciar' or q.get('tarefa') in ('triagem', 'spsa')):
        return 'Editing the model, even for a moment, only from inside the cage or by the owner. Ask the owner for a cage session (Entorno screen).'
    return None


# ---------------------------------------------------------------- gate

def _reg(**campos):
    campos = dict(t=time.strftime('%H:%M:%S'), **campos)
    try:
        with open(os.path.join(SES['pasta'], 'portao.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(campos, ensure_ascii=False) + '\n')
    except (OSError, KeyError):
        pass


class Portao(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def address_string(self):
        return 'gaiola'

    def _json(self, codigo, corpo):
        d = json.dumps(corpo, ensure_ascii=False).encode()
        self.send_response(codigo)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def _trata(self):
        n = int(self.headers.get('Content-Length') or 0)
        if n > SES.get('max_corpo', 4 << 20):
            _reg(recusa='body too large', caminho=self.path, bytes=n)
            return self._json(413, {'erro': 'request too large for the gate'})
        corpo = self.rfile.read(n) if n else b''
        caminho = self.path.split('?')[0]
        if caminho.startswith('/v1/'):
            return self._modelo(caminho, corpo)
        if caminho.startswith('/api/'):
            return self._api(caminho[5:], corpo)
        _reg(recusa='path', caminho=self.path)
        self._json(404, {'erro': 'the gate only forwards /v1/ (model) and /api/ (weights)'})

    def _modelo(self, caminho, corpo):
        if caminho not in ('/v1/messages', '/v1/messages/count_tokens', '/v1/models', '/v1/chat/completions'):
            _reg(recusa='model route', caminho=caminho)
            return self._json(404, {'erro': 'model route not on the list'})
        SES['pedidos'] = SES.get('pedidos', 0) + 1
        if SES['pedidos'] > SES.get('max_pedidos', 600):
            _reg(recusa='request budget')
            return self._json(429, {'error': {'type': 'rate_limit_error', 'message': 'session request budget exhausted'}})
        if corpo:
            try:
                j = json.loads(corpo)
                if isinstance(j.get('max_tokens'), int) and j['max_tokens'] > 8192:
                    j['max_tokens'] = 8192
                    corpo = json.dumps(j).encode()
            except ValueError:
                pass
        t0 = time.time()
        with SES['vaga']:
            c = http.client.HTTPConnection('127.0.0.1', PORTA_MODELO, timeout=900)
            cab = {k: v for k, v in self.headers.items() if k.lower() in ('content-type', 'accept', 'anthropic-version', 'anthropic-beta')}
            cab['Content-Length'] = str(len(corpo))
            c.request(self.command, self.path, corpo or None, cab)
            r = c.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() in ('content-type', 'cache-control'):
                    self.send_header(k, v)
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            total = 0
            while True:
                p = r.read1(65536)
                if not p:
                    break
                total += len(p)
                self.wfile.write(b'%x\r\n' % len(p) + p + b'\r\n')
                self.wfile.flush()
            self.wfile.write(b'0\r\n\r\n')
            c.close()
        _reg(modelo=caminho, entrou=len(corpo), saiu=total, seg=round(time.time() - t0, 1), status=r.status)

    def _api(self, nome, corpo):
        try:
            q = json.loads(corpo) if corpo else {}
        except ValueError:
            q = {}
        from urllib.parse import parse_qs, urlparse
        q = dict({k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}, **q)
        if nome not in LEITURA and nome not in EDITA:
            _reg(recusa='weights route', rota=nome)
            return self._json(403, {'erro': f'Route {nome} does not pass through the gate: it leaves an edit switched on or is owner-only.'})
        if nome in EDITA:
            falta = [c for c in PORQUE[nome] if len(str(q.get(c) or '').strip()) < 8]
            if falta:
                _reg(recusa='missing the why', rota=nome, falta=falta)
                return self._json(400, {'erro': 'Before editing, write ' + ', '.join(falta) + ' (one sentence each). Without them the attempt does not run.'})
            if nome in TIPO:
                try:
                    ok = 0 <= float(q.get('chance')) <= 100
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    _reg(recusa='missing chance', rota=nome)
                    return self._json(400, {'erro': 'Before editing, write chance = a number from 0 to 100: the chance that this edit succeeds '
                                                    '(gains more than it loses, with at most a 10% chance of being luck). The code scores it later.'})
                if TIPO[nome] not in SES.get('viu', ()):
                    _reg(recusa='missing precedentes', rota=nome)
                    return self._json(400, {'erro': f'Before editing, see what has already been tried: call precedentes with tipo = {TIPO[nome]} '
                                                    '(and the layers, if any). Then repeat the request.'})
            if nome == 'agent_sandbox_iniciar':
                if q.get('tarefa') != 'triagem':
                    _reg(recusa='entorno task', tarefa=q.get('tarefa'))
                    return self._json(403, {'erro': 'Through the gate only triage (triagem). Calibrating, measuring and blind search are owner-only.'})
                q['esperar'] = 1
            if nome == 'conceito_ensaio':
                q['segundos'] = min(int(q.get('segundos', 60)), 300)
            usados = SES.setdefault('usos', {})
            usados[nome] = usados.get(nome, 0) + 1
            if usados[nome] > EDITA[nome]:
                _reg(recusa='budget', rota=nome)
                return self._json(429, {'erro': f'The budget for {nome} in this session is exhausted ({EDITA[nome]}).'})
        t0 = time.time()
        try:
            if nome in SRV.SEM_TRAVA:
                saida = SRV.ROTAS[nome](None, q)
            else:
                with SRV.TRAVA:
                    saida = SRV.ROTAS[nome](SRV.sessao(), q)
            codigo = 200
            if nome == 'grader_precedentes':
                SES['viu'] = set(SES.get('viu', ())) | {str(q.get('tipo'))}
        except SystemExit as e:
            saida, codigo = {'erro': getattr(e, 'msg', 'error')}, 400
        except Exception as e:
            saida, codigo = {'erro': f'{type(e).__name__}: {e}'}, 500
        _reg(pesos=nome, edita=nome in EDITA, seg=round(time.time() - t0, 1), status=codigo,
             pedido=q if nome in EDITA else {k: (v if len(str(v)) < 200 else str(v)[:200] + '…') for k, v in q.items()})
        self._json(codigo, saida)

    do_GET = do_POST = _trata


class _Servidor(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def get_request(self):
        r, _ = super().get_request()
        return r, ('gaiola', 0)


# ---------------------------------------------------------------- cage session

PROPS = ['DynamicUser=yes', 'PrivateNetwork=yes', 'ProtectHome=tmpfs', 'PrivateDevices=yes', 'ProtectSystem=strict',
         'ProtectKernelTunables=yes', 'ProtectKernelModules=yes', 'ProtectKernelLogs=yes', 'ProtectControlGroups=yes',
         'ProtectClock=yes', 'ProtectHostname=yes', 'ProtectProc=invisible', 'ProcSubset=pid', 'CapabilityBoundingSet=',
         'AmbientCapabilities=', 'NoNewPrivileges=yes', 'RestrictSUIDSGID=yes', 'LockPersonality=yes', 'RestrictNamespaces=yes',
         'RestrictRealtime=yes', 'SystemCallArchitectures=native',
         'SystemCallFilter=~@mount @reboot @swap @module @raw-io @debug @obsolete @cpu-emulation @clock', 'SystemCallErrorNumber=EPERM',
         'InaccessiblePaths=-/mnt', 'InaccessiblePaths=-/media', 'InaccessiblePaths=-/srv',
         'InaccessiblePaths=-/var/lib/docker', 'InaccessiblePaths=-/run/docker.sock', 'InaccessiblePaths=-/etc/pesos-vivo',
         'InaccessiblePaths=-/var/lib/pesos-gaiola', 'InaccessiblePaths=-/usr/local/lib/pesos-vivo', 'InaccessiblePaths=-/etc/sudoers.d',
         'TemporaryFileSystem=/opt:ro,mode=755', 'TemporaryFileSystem=/tmp:size=512M,mode=1777', 'TemporaryFileSystem=/var/tmp:size=16M,mode=1777', 'MemoryMax=6G', 'MemorySwapMax=0', 'CPUQuota=400%', 'TasksMax=256',
         'KillMode=control-group', 'UMask=0077']


def _preparar_base():
    os.makedirs(BASE + '/skill', exist_ok=True)
    for a in ('sandbox_worker.py', 'mcp_server.py'):
        shutil.copy(os.path.join(AQUI, a), os.path.join(BASE, a))
    skill = os.environ.get('PESOS_SKILL', os.path.join(AQUI, 'skill', 'SKILL.md'))
    if os.path.exists(skill):
        t = open(skill, encoding='utf-8').read().replace('127.0.0.1:8198', '127.0.0.1:8199')
        open(BASE + '/skill/SKILL.md', 'w', encoding='utf-8').write(t)
    claude = os.path.realpath(os.environ.get('PESOS_AGENTE') or shutil.which('claude') or '/usr/local/bin/claude')
    for raiz, _, arqs in os.walk(BASE):
        os.chmod(raiz, 0o755)
        for a in arqs:
            os.chmod(os.path.join(raiz, a), 0o644)
    return claude


def _parcial(linha):
    """What the model is thinking or writing right now, piece by piece (cleared when the whole message arrives)."""
    try:
        ev = json.loads(linha)['event']
    except (ValueError, KeyError):
        return
    if ev.get('type') == 'content_block_start':
        tipo = ev.get('content_block', {}).get('type')
        SES['parcial'] = {'k': 'pensa' if tipo == 'thinking' else 'ia', 'x': ''} if tipo in ('thinking', 'text') else None
    elif ev.get('type') == 'content_block_delta' and SES.get('parcial'):
        d = ev.get('delta', {})
        SES['parcial']['x'] += d.get('thinking') or d.get('text') or ''


def _manda(texto):
    SES['proc'].stdin.write(json.dumps({'type': 'user', 'message': {'role': 'user', 'content': [{'type': 'text', 'text': texto}]}}, ensure_ascii=False) + '\n')
    SES['proc'].stdin.flush()
    SES['falas'].append({'k': 'tu', 'x': texto})
    SES['aguardando'] = False
    with open(os.path.join(SES['pasta'], 'conversa.txt'), 'a', encoding='utf-8') as f:
        f.write(time.strftime('%H:%M:%S') + ' OWNER: ' + texto + '\n')


def a_dizer(_, q):
    texto = (q.get('texto') or '').strip()
    if not SES.get('rodando') or SES.get('sonda'):
        pv.fim('There is no open conversation in the cage. Start a session.')
    if not texto:
        pv.fim('write the message')
    _manda(texto[:20000])
    return {'ok': True}


def _ler_saida(p):
    for linha in p.stdout:
        if '"stream_event"' in linha[:60]:
            _parcial(linha)
            continue
        with open(os.path.join(SES['pasta'], 'sessao.jsonl'), 'a', encoding='utf-8') as f:
            f.write(linha)
        try:
            e = json.loads(linha)
        except ValueError:
            if linha.strip() and not linha.startswith('[claude-code:'):      # internal agent notice, not speech
                SES['falas'].append({'k': 'txt', 'x': linha.strip()[:400]})
            continue
        if e.get('type') == 'assistant':
            SES['parcial'] = None
            for x in e.get('message', {}).get('content', []):
                if x.get('type') == 'text' and x['text'].strip():
                    SES['falas'].append({'k': 'ia', 'x': x['text'].strip()})
                elif x.get('type') == 'thinking' and (x.get('thinking') or '').strip():
                    SES['falas'].append({'k': 'pensa', 'x': x['thinking'].strip()})
                elif x.get('type') == 'tool_use':
                    SES['falas'].append({'k': 'chamou', 'x': x['name'] + ' ' + json.dumps(x.get('input'), ensure_ascii=False)[:300]})
        elif e.get('type') == 'user':
            c = e.get('message', {}).get('content', [])
            for x in c if isinstance(c, list) else []:
                if x.get('type') == 'tool_result':
                    r = x.get('content')
                    r = r if isinstance(r, str) else ' '.join(y.get('text', '') for y in r or [] if isinstance(y, dict))
                    SES['falas'].append({'k': 'voltou', 'x': r.strip()[:600]})
        elif e.get('type') == 'result':
            SES['aguardando'], SES['parcial'] = True, None
            SES['falas'].append({'k': 'fim', 'x': f"{'error' if e.get('is_error') else 'replied'} in {(e.get('duration_ms') or 0) / 1000:.0f} s, {e.get('num_turns')} turns"})
        elif e.get('sonda') is not None:
            SES['falas'].append({'k': 'sonda', 'x': e})
    p.wait()
    SES.update(rodando=False, fim=time.time(), codigo=p.returncode)
    try:
        SES['servidor'].shutdown()
        SES['servidor'].server_close()
        shutil.rmtree(SES['run'], ignore_errors=True)
    except BaseException:
        pass
    SRV._diario(evento='cage: session ended', id=SES['id'], codigo=p.returncode, pedidos=SES.get('pedidos', 0), usos=SES.get('usos', {}))


def a_iniciar(_, q):
    if SES.get('rodando'):
        pv.fim('A cage session is already running. Stop it or wait for it to finish.')
    tarefa, sonda = (q.get('tarefa') or '').strip(), bool(q.get('sonda'))
    if not tarefa and not sonda:
        pv.fim('write the task')
    limite = max(30, min(4 * 3600, int(float(q.get('minutos', 20)) * 60)))
    ident = time.strftime('%Y%m%d-%H%M%S')
    pasta, run = os.path.join(REG, ident), os.path.join(RUN, ident)
    os.makedirs(pasta, exist_ok=True)
    os.makedirs(RUN, exist_ok=True)
    os.chmod(RUN, 0o711)
    os.makedirs(run, exist_ok=True)
    os.chmod(run, 0o711)                                        # only whoever knows the socket name gets in
    soquete = os.path.join(run, secrets.token_hex(16) + '.sock')
    claude = _preparar_base()
    servidor = _Servidor(soquete, Portao)
    os.chmod(soquete, 0o666)
    modelo = json.load(SRV.urllib.request.urlopen(f'http://127.0.0.1:{PORTA_MODELO}/v1/models', timeout=10))['data'][0]['id']
    SES.clear()
    SES.update(id=ident, pasta=pasta, run=run, rodando=True, inicio=time.time(), limite=limite, tarefa=tarefa, falas=[], pedidos=0, usos={},
               vaga=threading.Semaphore(2), servidor=servidor, max_pedidos=int(q.get('max_pedidos', 600)), sonda=sonda)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    open(os.path.join(pasta, 'tarefa.txt'), 'w', encoding='utf-8').write(tarefa)
    cmd = ['systemd-run', '--unit', f'pesos-gaiola-{ident}', '--collect', '--pipe', '--wait', '--quiet', '-p', f'RuntimeMaxSec={limite}',
           '-p', f'BindReadOnlyPaths={BASE}:/opt/gaiola', '-p', f'BindReadOnlyPaths={claude}:/opt/claude',
           '-p', f'BindReadOnlyPaths={soquete}:/opt/portao.sock', '-E', 'HOME=/tmp/casa', '-E', f'GAIOLA_MODELO={modelo}',
           '-E', f'GAIOLA_SONDA={"1" if sonda else ""}', '-E', f'GAIOLA_TAREFA={tarefa[:20000]}', '--working-directory=/tmp']
    for p in PROPS:
        cmd += ['-p', p]
    cmd += ['/usr/bin/python3', '-I', '/opt/gaiola/sandbox_worker.py']
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    SES['proc'] = proc
    if not sonda:
        _manda(tarefa)
    threading.Thread(target=_ler_saida, args=(proc,), daemon=True).start()
    SRV._diario(evento='cage: session started', id=ident, minutos=round(limite / 60), tarefa=tarefa[:200], sonda=sonda)
    if q.get('esperar'):
        while SES.get('rodando'):
            time.sleep(0.5)
        return a_estado(None, {})
    return {'id': ident}


def a_parar(_, q):
    if SES.get('rodando'):
        subprocess.run(['systemctl', 'stop', f'pesos-gaiola-{SES["id"]}'], capture_output=True)
    return {'ok': True}


def a_estado(_, q):
    de = int(q.get('de', 0))
    s = {k: SES.get(k) for k in ('id', 'rodando', 'tarefa', 'pedidos', 'usos', 'codigo', 'sonda', 'aguardando')}
    if SES.get('inicio'):
        s['segundos'] = round((SES.get('fim') or time.time()) - SES['inicio'])
        s['limite'] = SES['limite']
    falas = SES.get('falas', [])
    return {'sessao': s, 'falas': falas[de:de + 200], 'total': len(falas), 'janela': estado_janela(), 'parcial': SES.get('parcial') if SES.get('rodando') else None}


def a_liberar(_, q):
    """Owner only, after checking: removes the lock if the weights are equal to the disk."""
    if not _limpo():
        pv.fim('Some weights still differ from the disk. Restore everything (or reload the model) before releasing the port.')
    while _ipt('-C'):
        _ipt('-D')
    JAN.update(fechada=False, desde=None, motivo='')
    return {'ok': True}


def rotas():
    return {'sandbox_iniciar': a_iniciar, 'sandbox_parar': a_parar, 'sandbox_estado': a_estado, 'sandbox_dizer': a_dizer, 'janela_liberar': a_liberar}


def ligar(srv):
    global SRV
    SRV = srv
    LOCAIS.update({'127.0.0.1', '::1'})
    for ip in subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split():
        LOCAIS.add(ip)
    if not os.path.exists(CHAVE_ARQ):
        os.makedirs(os.path.dirname(CHAVE_ARQ), exist_ok=True)
        fd = os.open(CHAVE_ARQ, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, secrets.token_hex(24).encode())
        os.close(fd)
    os.makedirs(REG, exist_ok=True)
    os.chmod(REG, 0o700)
    antigo = pv.Memoria.gravar

    def gravar(self, end, dados):                        # every write to the weights passes through here: exclusivity first
        if not JAN['fechada'] and getattr(SRV.SES.get('s'), 'porta', PORTA_MODELO) == PORTA_MODELO:
            fechar('weights edit')
        return antigo(self, end, dados)
    pv.Memoria.gravar = gravar
    threading.Thread(target=_vigia, daemon=True).start()
    threading.Thread(target=_retomar, daemon=True).start()


def _retomar():
    """The server crashed with a trial switched on: the timer died with it. Restores before reopening the port."""
    if not os.path.exists(SRV.ENSAIO_ARQ):
        return
    def volta():
        if os.path.exists(SRV.ENSAIO_ARQ):
            info = json.load(open(SRV.ENSAIO_ARQ))
            SRV._forca(info['nome'], 'conceito', 1)
            os.remove(SRV.ENSAIO_ARQ)
            SRV._diario(evento='trial restored after server crash', nome=info['nome'])
    pv.insistir('Editor', 'trial restore after a crash', volta)
