[English](../../../docs/development.md) · [中文](../../zh/docs/development.md) · [हिन्दी](../../hi/docs/development.md) · [Español](../../es/docs/development.md) · [العربية](../../ar/docs/development.md) · [Hrvatski](../../hr/docs/development.md) · **Български** · [Italiano](../../it/docs/development.md) · [Deutsch](../../de/docs/development.md)

# Промяна на кода

Обратно към [документацията](README.md). [Какво прави всеки файл](files.md) изброява всички файлове.

Няма стъпка за компилиране и няма framework: Python с `numpy` и `gguf` и един HTML файл. Екраните и съобщенията са на английски; имената в кода са на португалски.

## Пускане на тестовете

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

Нужен им е Linux, но не и модел, GPU или root. Работят с измислени модели и симулирана памет.

За да пробвате Debugger без GPU, използвайте [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py).

## Редактиране на страница

Всяка страница е секция в `panel.html`, под `<!-- ===== TAB name (was name.html) ===== -->`. Сървърът чете файла отново, когато се промени, затова е достатъчно да презаредите страницата. При промени в Python файловете е нужен рестарт; моделът запазва редакциите си, но **Undo** губи историята си.

## Добавяне на раздел

1. **`tabs.py`:** секция със заглавен ред `# ===== mytab (was mytab.py) =====` и две функции:
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   Маршрутът е `def f(session, q)`. Връща речник, а отказва с `pv.fim('message')`.
2. **`live_weights_server.py`:** добавете маршрутите с `ROTAS.update(tabs.mytab_rotas())`, извикайте `tabs.mytab_ligar(...)` в края на файла и подавайте страницата в `_trata`.
3. **`panel.html`:** секцията на страницата и един запис в `ABAS`.
4. **`tests.py`:** група в `GRUPOS`.

## Правила за код, който пише в теглата

- Вземете резервацията с `pv.iniciar(...)`, за да не се засекат никога две задачи.
- Поемете собствеността с `pv.tomar(session, tab, tensor)`, преди да пишете, и я върнете с `pv.devolver(...)`.
- Дръжте `srv.TRAVA`, докато пипате сесията.
- Връщайте теглата във `finally` и проверявайте, че нищо не се различава от файла.
- Сравнявайте всеки ефект със случайна контрола със същия размер.
