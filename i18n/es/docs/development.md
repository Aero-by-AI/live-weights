[English](../../../docs/development.md) · [中文](../../zh/docs/development.md) · [हिन्दी](../../hi/docs/development.md) · **Español** · [العربية](../../ar/docs/development.md) · [Hrvatski](../../hr/docs/development.md) · [Български](../../bg/docs/development.md) · [Italiano](../../it/docs/development.md) · [Deutsch](../../de/docs/development.md)

# Modificar el código

Volver a la [documentación](README.md). [Qué hace cada archivo](files.md) los enumera todos.

No hay paso de compilación ni framework: Python con `numpy` y `gguf`, y un archivo HTML. Las pantallas y los mensajes están en inglés; los nombres en el código están en portugués.

## Ejecutar las pruebas

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

Necesitan Linux, pero ni modelo, ni GPU, ni root. Se ejecutan con modelos inventados y memoria simulada.

Para probar el Debugger sin GPU, usa [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py).

## Editar una página

Cada página es una sección de `panel.html`, bajo `<!-- ===== TAB name (was name.html) ===== -->`. El servidor vuelve a leer el archivo cuando cambia, así que basta con recargar la página. Los cambios en los archivos de Python requieren reiniciar; el modelo conserva sus ediciones, pero **Undo** pierde su historial.

## Añadir una pestaña

1. **`tabs.py`:** una sección con el encabezado `# ===== mytab (was mytab.py) =====` y dos funciones:
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   Una ruta es `def f(session, q)`. Devuelve un diccionario y rechaza con `pv.fim('message')`.
2. **`live_weights_server.py`:** añade las rutas con `ROTAS.update(tabs.mytab_rotas())`, llama a `tabs.mytab_ligar(...)` al final del archivo y sirve la página en `_trata`.
3. **`panel.html`:** la sección de la página y una entrada en `ABAS`.
4. **`tests.py`:** un grupo en `GRUPOS`.

## Reglas para el código que escribe en los pesos

- Toma la reserva con `pv.iniciar(...)`, para que dos trabajos nunca coincidan.
- Toma la propiedad con `pv.tomar(session, tab, tensor)` antes de escribir y devuélvela con `pv.devolver(...)`.
- Mantén `srv.TRAVA` mientras tocas la sesión.
- Devuelve los pesos en un `finally` y comprueba que nada difiere del archivo.
- Compara cada efecto con un control aleatorio del mismo tamaño.
