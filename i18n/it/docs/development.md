[English](../../../docs/development.md) · [中文](../../zh/docs/development.md) · [हिन्दी](../../hi/docs/development.md) · [Español](../../es/docs/development.md) · [العربية](../../ar/docs/development.md) · [Hrvatski](../../hr/docs/development.md) · [Български](../../bg/docs/development.md) · **Italiano** · [Deutsch](../../de/docs/development.md)

# Modificare il codice

Torna alla [documentazione](README.md). [Che cosa fa ogni file](files.md) elenca tutti i file.

Non c'è una fase di build e non c'è un framework: Python con `numpy` e `gguf`, e un file HTML. Schermate e messaggi sono in inglese; i nomi nel codice sono in portoghese.

## Eseguire i test

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

Richiedono Linux, ma non un modello, una GPU o root. Girano su modelli inventati e memoria simulata.

Per provare il Debugger senza GPU, usa [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py).

## Modificare una pagina

Ogni pagina è una sezione di `panel.html`, sotto `<!-- ===== TAB name (was name.html) ===== -->`. Il server rilegge il file quando cambia, quindi basta ricaricare la pagina. Le modifiche ai file Python richiedono un riavvio; il modello conserva le sue modifiche, ma **Undo** perde la cronologia.

## Aggiungere una scheda

1. **`tabs.py`:** una sezione con l'intestazione `# ===== mytab (was mytab.py) =====` e due funzioni:
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   Una route è `def f(session, q)`. Restituisce un dizionario e rifiuta con `pv.fim('message')`.
2. **`live_weights_server.py`:** aggiungi le route con `ROTAS.update(tabs.mytab_rotas())`, chiama `tabs.mytab_ligar(...)` alla fine del file e servi la pagina in `_trata`.
3. **`panel.html`:** la sezione della pagina e una voce in `ABAS`.
4. **`tests.py`:** un gruppo in `GRUPOS`.

## Regole per il codice che scrive nei pesi

- Prendi la prenotazione con `pv.iniciar(...)`, così due lavori non si incrociano mai.
- Prendi la proprietà con `pv.tomar(session, tab, tensor)` prima di scrivere, e restituiscila con `pv.devolver(...)`.
- Tieni `srv.TRAVA` mentre tocchi la sessione.
- Rimetti a posto i pesi in un `finally`, e verifica che nulla differisca dal file.
- Confronta ogni effetto con un controllo casuale della stessa entità.
