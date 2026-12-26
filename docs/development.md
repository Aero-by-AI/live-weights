**English** · [中文](../i18n/zh/docs/development.md) · [हिन्दी](../i18n/hi/docs/development.md) · [Español](../i18n/es/docs/development.md) · [العربية](../i18n/ar/docs/development.md) · [Hrvatski](../i18n/hr/docs/development.md) · [Български](../i18n/bg/docs/development.md) · [Italiano](../i18n/it/docs/development.md) · [Deutsch](../i18n/de/docs/development.md)

# Changing the code

Back to the [documentation](README.md). [What each file does](files.md) lists every file.

There is no build step and no framework: Python with `numpy` and `gguf`, and one HTML file. Screens and messages are in English; names in the code are in Portuguese.

## Run the tests

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

They need Linux, but no model, GPU or root. They run on made-up models and simulated memory.

To try the Debugger without a GPU, use [`engine/gufo-debugger/fake_engine.py`](../engine/gufo-debugger/fake_engine.py).

## Edit a page

Every page is a section of `panel.html`, under `<!-- ===== TAB name (was name.html) ===== -->`. The server reads the file again when it changes, so reloading the page is enough. Changes to the Python files need a restart; the model keeps its edits, but **Undo** loses its history.

## Add a tab

1. **`tabs.py`:** a section with the header `# ===== mytab (was mytab.py) =====` and two functions:
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   A route is `def f(session, q)`. It returns a dictionary, and refuses with `pv.fim('message')`.
2. **`live_weights_server.py`:** add the routes with `ROTAS.update(tabs.mytab_rotas())`, call `tabs.mytab_ligar(...)` at the end of the file, and serve the page in `_trata`.
3. **`panel.html`:** the page section, and one entry in `ABAS`.
4. **`tests.py`:** a group in `GRUPOS`.

## Rules for code that writes to the weights

- Take the reservation with `pv.iniciar(...)`, so two jobs never meet.
- Take ownership with `pv.tomar(session, tab, tensor)` before writing, and give it back with `pv.devolver(...)`.
- Hold `srv.TRAVA` while you touch the session.
- Give the weights back in a `finally`, and check that nothing differs from the file.
- Compare every effect with a random control of the same size.
