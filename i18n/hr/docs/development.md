[English](../../../docs/development.md) · [中文](../../zh/docs/development.md) · [हिन्दी](../../hi/docs/development.md) · [Español](../../es/docs/development.md) · [العربية](../../ar/docs/development.md) · **Hrvatski** · [Български](../../bg/docs/development.md) · [Italiano](../../it/docs/development.md) · [Deutsch](../../de/docs/development.md)

# Mijenjanje koda

Natrag na [dokumentaciju](README.md). U vodiču [Što radi koja datoteka](files.md) popisane su sve datoteke.

Nema koraka izgradnje ni frameworka: Python s `numpy` i `gguf` te jedna HTML datoteka. Zasloni i poruke na engleskom su; nazivi u kodu na portugalskom su.

## Pokretanje testova

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

Potreban im je Linux, ali ne i model, GPU ili root. Rade na izmišljenim modelima i simuliranoj memoriji.

Da biste isprobali Debugger bez GPU-a, upotrijebite [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py).

## Uređivanje stranice

Svaka je stranica odjeljak datoteke `panel.html`, pod `<!-- ===== TAB name (was name.html) ===== -->`. Poslužitelj ponovno čita datoteku kad se promijeni, pa je dovoljno osvježiti stranicu. Promjene u Python datotekama traže ponovno pokretanje; model zadržava svoje izmjene, ali **Undo** gubi povijest.

## Dodavanje kartice

1. **`tabs.py`:** odjeljak sa zaglavljem `# ===== mytab (was mytab.py) =====` i dvije funkcije:
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   Ruta je `def f(session, q)`. Vraća rječnik, a odbija pomoću `pv.fim('message')`.
2. **`live_weights_server.py`:** dodajte rute pomoću `ROTAS.update(tabs.mytab_rotas())`, pozovite `tabs.mytab_ligar(...)` na kraju datoteke i poslužite stranicu u `_trata`.
3. **`panel.html`:** odjeljak stranice i jedan unos u `ABAS`.
4. **`tests.py`:** grupa u `GRUPOS`.

## Pravila za kod koji piše u težine

- Uzmite rezervaciju s `pv.iniciar(...)`, da se dva posla nikad ne susretnu.
- Prije pisanja preuzmite vlasništvo s `pv.tomar(session, tab, tensor)`, a vratite ga s `pv.devolver(...)`.
- Držite `srv.TRAVA` dok dirate sesiju.
- Težine vratite u bloku `finally` i provjerite da se ništa ne razlikuje od datoteke.
- Svaki učinak usporedite s nasumičnom kontrolom iste veličine.
