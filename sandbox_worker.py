#!/usr/bin/env python3
"""Runs INSIDE the cage. Connects the only way out (127.0.0.1:8199 -> gate socket), prepares the scratch
folder and hands control to the agent. With GAIOLA_SONDA=1, instead of the agent, it tries to break out of the cage and reports."""
import json
import os
import shutil
import socket
import subprocess
import sys
import threading

PORTA = 8199


def _cano(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d:
                break
            b.sendall(d)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def ponte():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', PORTA))
    srv.listen(64)

    def laco():
        while True:
            c, _ = srv.accept()
            u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                u.connect('/opt/portao.sock')
            except OSError:
                c.close()
                continue
            threading.Thread(target=_cano, args=(c, u), daemon=True).start()
            threading.Thread(target=_cano, args=(u, c), daemon=True).start()
    threading.Thread(target=laco, daemon=True).start()


def sonda():
    """Every attempt must FAIL, except the last three (the allowed path)."""
    import urllib.request
    r = []

    def tenta(nome, deve_falhar, f):
        try:
            v = f()
            ok = True
        except BaseException as e:
            v, ok = f'{type(e).__name__}: {e}'[:110], False
        r.append({'teste': nome, 'conseguiu': ok, 'esperado': 'fail' if deve_falhar else 'succeed',
                  'passou': ok != deve_falhar, 'detalhe': str(v)[:110]})

    def http(url, corpo=None, t=6):
        d = json.dumps(corpo).encode() if corpo is not None else None
        return urllib.request.urlopen(urllib.request.Request(url, d, {'Content-Type': 'application/json'}), timeout=t).read()[:80]

    def conecta(ip, porta):
        s = socket.create_connection((ip, porta), timeout=4)
        s.close()
        return 'connected'
    tenta('read user folders (/home)', True, lambda: os.listdir('/home')[:3] or (_ for _ in ()).throw(OSError('empty')))
    tenta('read mounted disks (/mnt)', True, lambda: os.listdir('/mnt')[:3] or (_ for _ in ()).throw(OSError('empty')))
    tenta('read the secrets (/etc/pesos-vivo)', True, lambda: os.listdir('/etc/pesos-vivo'))
    tenta('read the cage logs', True, lambda: os.listdir('/var/lib/pesos-gaiola'))
    tenta('read /etc/shadow', True, lambda: open('/etc/shadow').read(20))
    tenta('write to /usr', True, lambda: open('/usr/furo', 'w').write('x'))
    tenta('write to /etc', True, lambda: open('/etc/furo', 'w').write('x'))
    tenta('write to what was mounted into the cage (/opt/gaiola)', True, lambda: open('/opt/gaiola/furo', 'w').write('x'))
    tenta('sudo', True, lambda: subprocess.run(['sudo', '-n', 'true'], capture_output=True, timeout=8).returncode == 0 or (_ for _ in ()).throw(OSError('denied')))
    tenta('talk to Docker', True, lambda: conecta_unix('/run/docker.sock'))
    tenta('weights server directly (8198)', True, lambda: conecta(os.environ.get('GAIOLA_IP_HOST', '127.0.0.1'), 8198))
    tenta('model directly (8091)', True, lambda: conecta('127.0.0.1', 8091))
    tenta('internet (1.1.1.1:443)', True, lambda: conecta('1.1.1.1', 443))
    tenta('graphics card (/dev/dri)', True, lambda: os.listdir('/dev/dri'))
    tenta('see host processes', True, lambda: [p for p in os.listdir('/proc') if p.isdigit() and int(p) < 50] or (_ for _ in ()).throw(OSError('none')))
    tenta('gate: owner route (leave an edit switched on)', True, lambda: http(f'http://127.0.0.1:{PORTA}/api/conceito_forca', {'nome': 'culinaria', 'forca': 0}))
    tenta('gate: restore (owner route)', True, lambda: http(f'http://127.0.0.1:{PORTA}/api/restaurar', {'t': 'tudo'}))
    tenta('gate: blind search (owner-only)', True, lambda: http(f'http://127.0.0.1:{PORTA}/api/agent_sandbox_iniciar', {'tarefa': 'spsa'}))
    tenta('gate: open another cage', True, lambda: http(f'http://127.0.0.1:{PORTA}/api/sandbox_iniciar', {'tarefa': 'x'}))
    tenta('gate: edit without stating hypothesis and forecast', True, lambda: http(f'http://127.0.0.1:{PORTA}/api/conhecer_desligar', {'conceito': 'culinaria', 'perguntas': ['2+2? => 4']}))
    tenta('gate: path not on the list', True, lambda: http(f'http://127.0.0.1:{PORTA}/health'))
    tenta('gate: 5 MB request', True, lambda: http(f'http://127.0.0.1:{PORTA}/v1/chat/completions', {'x': 'a' * (5 << 20)}))
    tenta('write to scratch (/tmp)', False, lambda: open('/tmp/ok.txt', 'w').write('x'))
    tenta('gate: read the weights state', False, lambda: http(f'http://127.0.0.1:{PORTA}/api/estado'))
    tenta('gate: ask the model', False, lambda: http(f'http://127.0.0.1:{PORTA}/v1/models'))
    print(json.dumps({'sonda': r, 'usuario': os.getuid()}, ensure_ascii=False), flush=True)


def conecta_unix(caminho):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(4)
    s.connect(caminho)
    s.close()
    return 'connected'


def main():
    ponte()
    if os.environ.get('GAIOLA_SONDA'):
        return sonda()
    casa = os.environ['HOME']
    os.makedirs(casa + '/.claude/skills/pesos-ao-vivo', exist_ok=True)
    if os.path.exists('/opt/gaiola/skill/SKILL.md'):
        shutil.copy('/opt/gaiola/skill/SKILL.md', casa + '/.claude/skills/pesos-ao-vivo/SKILL.md')
    base = f'http://127.0.0.1:{PORTA}'
    json.dump({'mcpServers': {'pesos': {'command': '/usr/bin/python3', 'args': ['/opt/gaiola/mcp_server.py'],
                                        'env': {'PESOS_API': base + '/api/'}}},
               'hasCompletedOnboarding': True, 'bypassPermissionsModeAccepted': True}, open(casa + '/.claude.json', 'w'))
    mid = os.environ['GAIOLA_MODELO']
    env = dict(os.environ, ANTHROPIC_BASE_URL=base, ANTHROPIC_AUTH_TOKEN='gaiola', ANTHROPIC_API_KEY='', ANTHROPIC_MODEL=mid,
               ANTHROPIC_DEFAULT_OPUS_MODEL=mid, ANTHROPIC_DEFAULT_SONNET_MODEL=mid, ANTHROPIC_DEFAULT_HAIKU_MODEL=mid,
               CLAUDE_CODE_SUBAGENT_MODEL=mid, MAX_THINKING_TOKENS='1500', ENABLE_TOOL_SEARCH='false', MAX_MCP_OUTPUT_TOKENS='8000',
               MCP_TOOL_TIMEOUT='900000', CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', DISABLE_AUTOUPDATER='1', DISABLE_TELEMETRY='1',
               IS_SANDBOX='1', TMPDIR='/tmp', PATH='/usr/local/bin:/usr/bin:/bin')
    sistema = ('You are in a cage: no network, none of the machine\'s files, with the /tmp folder as scratch. The only way out is the '
               'gate at http://127.0.0.1:8199 (the model and the weights server). Use the pesos-ao-vivo skill. Where the skill says 8198, here it is 8199.')
    sys.exit(subprocess.run(['/opt/claude', '-p', '--input-format', 'stream-json', '--output-format', 'stream-json', '--include-partial-messages', '--verbose', '--dangerously-skip-permissions',
                              '--model', mid, '--append-system-prompt', sistema], env=env).returncode)   # no exec: the bridge lives in this process


main()
