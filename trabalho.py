"""Single reservation of the weights (23/12): one job at a time in the whole panel, whichever tab it comes from.
Whoever runs a job that writes to the weights, or measures with them, takes the reservation; if it is taken, the refusal says
who holds it and since when. It lives only in memory: restarting the server clears it.
Not to be confused with SRV.TRAVA, the short lock of each request: the reservation lasts the whole job and never waits."""
import contextlib
import os
import threading
import time

import pesos_vivo as pv

_T = threading.Lock()                        # guards DONO for an instant; never held during a job
DONO = None                                  # ticket of whoever holds the reservation


def _frase(f):
    return f"The weights are in use by {f['quem']}" + (f" ({f['oque']})" if f['oque'] else '') + f" since {f['hora']}."


def nascimento(pid):
    """When the process was born (changes if the number is reused), or None if it no longer exists."""
    try:
        with open(f'/proc/{int(pid)}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError, ValueError, TypeError):
        return None


def _da_vez():
    """The ticket that counts now. The one of an outside script (pid) dies with it: it never gets stuck."""
    f = DONO
    return None if f and f['pid'] and nascimento(f['pid']) != f['nasceu'] else f


def _tenta(quem, oque, passa, visita, pid):
    """(new ticket, None) or (None, ticket of whoever is ahead)."""
    global DONO
    with _T:
        f = _da_vez()
        nova = {'quem': quem, 'oque': oque, 'hora': time.strftime('%H:%M'), 'desde': time.time(), 'passa': passa, 'visita': None,
                'pid': pid, 'nasceu': nascimento(pid) if pid else None}
        if f is None:
            DONO = nova
        elif visita and quem in f['passa'] and f['visita'] is None:
            f['visita'] = nova
        else:
            return None, (f['visita'] or f) if visita and quem in f['passa'] else f
        return nova, None


def pegar(quem, oque='', passa=(), visita=False, pid=None):
    """Returns the reservation ticket, or refuses right away.
    passa   who may work while this ticket holds the reservation: 'Editor' (its writes) and whoever asks with visita=True.
    visita  (visit) enters the reservation of a holder that lets it through, one at a time; if the host leaves first, the visit inherits it.
    pid     outside process (script) that owns it; if it dies, the reservation is free."""
    nova, frente = _tenta(quem, oque, passa, visita, pid)
    return nova or pv.fim(_frase(frente))


def tentar(quem, oque=''):
    """pegar without the refusal: None if it is taken."""
    return _tenta(quem, oque, (), False, None)[0]


def soltar(ficha, estado=None):
    """Releases only if the ticket is still the current one. estado = job shown on screen: 'rodando' drops together with it, so nobody sees one without the other."""
    global DONO
    with _T:
        if ficha is None or DONO is None:
            return
        if DONO is ficha:
            if estado is not None:
                estado['rodando'] = False
            DONO = ficha['visita']
        elif DONO['visita'] is ficha:
            DONO['visita'] = None


def soltar_pid(pid):
    f = DONO
    if f and f['pid'] == pid:
        soltar(f)


def ocupado():
    """'' if the weights are free; otherwise the sentence saying who is using them."""
    f = _da_vez()
    return _frase(f) if f else ''


def exigir_livre():
    """For the Editor: a short write does not take the reservation, it just stays out of other people's jobs. Call with SRV.TRAVA held."""
    f = _da_vez()
    if f and 'Editor' not in f['passa']:
        pv.fim(_frase(f))


@contextlib.contextmanager
def reserva(quem, oque=''):
    f = pegar(quem, oque)
    try:
        yield f
    finally:
        soltar(f)

def insistir(quem, oque, fn, espera=10, vezes=60):
    """A restore that must happen: waits for the reservation as long as needed; only a run that failed counts as an attempt."""
    while vezes:
        f = tentar(quem, oque)
        if f:
            try:
                return fn()
            except BaseException:
                vezes -= 1
            finally:
                soltar(f)
        time.sleep(espera)


class Fila:
    """The reservation dressed as a threading.Lock: this is what troca.FILA, entorno.TRAVA_JOB and conhecer.OCUPADO are now."""
    def __init__(self, quem):
        self.quem, self.ficha = quem, None

    def pegar(self, quem=None, oque='', visita=False):
        self.ficha = pegar(quem or self.quem, oque, visita=visita)

    def acquire(self, blocking=True, timeout=-1):
        if blocking:
            self.pegar()                                     # the reservation never waits: it refuses, saying who holds it
            return True
        f = tentar(self.quem)
        self.ficha = f or self.ficha
        return f is not None

    def release(self):
        f, self.ficha = self.ficha, None
        soltar(f)

    def locked(self):
        return _da_vez() is not None

    def __enter__(self):
        self.pegar()

    def __exit__(self, *_):
        self.release()


def _erro(e):
    return (getattr(e, 'msg', None) or str(e) or 'error') if isinstance(e, SystemExit) else f'{type(e).__name__}: {e}'


def iniciar(job, fn, quem, oque='', antes=None, no_fim=None, passo=''):
    """The only background job starter for the tabs that show `job` (rodando, passo, pct, erro, fim).
    antes   saves the request to a file: runs with the reservation already held, so a refused request leaves no trace.
    no_fim  always runs, error or not, still holding the reservation (e.g. reapplying what is on)."""
    ficha = pegar(quem, oque)

    def roda():
        try:
            try:
                fn()
                job['fim'] = time.strftime('%H:%M:%S')
            except (Exception, SystemExit) as e:
                job['erro'] = _erro(e)
            if no_fim:
                try:
                    no_fim()
                except (Exception, SystemExit) as e:
                    job['erro'] = (job['erro'] + ' | ' if job['erro'] else '') + 'while reapplying: ' + (getattr(e, 'msg', None) or str(e))
        finally:
            soltar(ficha, job)
    try:
        job.update(rodando=True, erro='', pct=0, fim='', passo=passo)
        if antes:
            antes()
        threading.Thread(target=roda, daemon=True).start()
    except BaseException:
        soltar(ficha, job)
        raise
    return {'ok': True}
