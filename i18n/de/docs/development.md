[English](../../../docs/development.md) · [中文](../../zh/docs/development.md) · [हिन्दी](../../hi/docs/development.md) · [Español](../../es/docs/development.md) · [العربية](../../ar/docs/development.md) · [Hrvatski](../../hr/docs/development.md) · [Български](../../bg/docs/development.md) · [Italiano](../../it/docs/development.md) · **Deutsch**

# Den Code ändern

Zurück zur [Dokumentation](README.md). [Was jede Datei tut](files.md) führt alle Dateien auf.

Es gibt keinen Build-Schritt und kein Framework: Python mit `numpy` und `gguf` und eine HTML-Datei. Oberfläche und Meldungen sind auf Englisch; die Namen im Code sind auf Portugiesisch.

## Die Tests ausführen

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

Sie brauchen Linux, aber kein Modell, keine GPU und kein root. Sie laufen mit erfundenen Modellen und simuliertem Speicher.

Um den Debugger ohne GPU auszuprobieren, benutze [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py).

## Eine Seite bearbeiten

Jede Seite ist ein Abschnitt von `panel.html`, unter `<!-- ===== TAB name (was name.html) ===== -->`. Der Server liest die Datei neu ein, wenn sie sich ändert; es genügt also, die Seite neu zu laden. Änderungen an den Python-Dateien erfordern einen Neustart. Das Modell behält dabei seine Änderungen, aber **Undo** verliert seinen Verlauf.

## Einen Tab hinzufügen

1. **`tabs.py`:** ein Abschnitt mit dem Header `# ===== mytab (was mytab.py) =====` und zwei Funktionen:
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   Eine Route ist `def f(session, q)`. Sie gibt ein Dictionary zurück und lehnt mit `pv.fim('message')` ab.
2. **`live_weights_server.py`:** Füge die Routen mit `ROTAS.update(tabs.mytab_rotas())` hinzu, ruf am Ende der Datei `tabs.mytab_ligar(...)` auf und liefere die Seite in `_trata` aus.
3. **`panel.html`:** der Abschnitt der Seite und ein Eintrag in `ABAS`.
4. **`tests.py`:** eine Gruppe in `GRUPOS`.

## Regeln für Code, der in die Gewichte schreibt

- Hol dir mit `pv.iniciar(...)` die Reservierung, damit sich nie zwei Jobs in die Quere kommen.
- Übernimm vor dem Schreiben mit `pv.tomar(session, tab, tensor)` den Besitz und gib ihn mit `pv.devolver(...)` zurück.
- Halte `srv.TRAVA`, solange du auf die Session zugreifst.
- Stell die Gewichte in einem `finally` wieder her und prüfe, dass nichts von der Datei abweicht.
- Vergleiche jeden Effekt mit einer gleich großen Zufallskontrolle.
