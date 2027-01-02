[English](../../../docs/getting-started.md) · [中文](../../zh/docs/getting-started.md) · [हिन्दी](../../hi/docs/getting-started.md) · **Español** · [العربية](../../ar/docs/getting-started.md) · [Hrvatski](../../hr/docs/getting-started.md) · [Български](../../bg/docs/getting-started.md) · [Italiano](../../it/docs/getting-started.md) · [Deutsch](../../de/docs/getting-started.md)

# Primeros pasos

Volver a la [documentación](README.md).

## Qué necesitas

- Linux y root. El servidor lee y escribe la memoria de otro proceso.
- Python 3 con `venv`.
- Un modelo GGUF ya cargado por [Gufo](https://github.com/gufo-org/gufo) en la GPU, o por `llama-server` de [llama.cpp](https://github.com/ggml-org/llama.cpp) en la GPU (probado con Vulkan) o en la CPU. La mayor parte del trabajo se hizo con Gufo 0.42 y Qwen4-35B-A3B Q8_0; [algunas herramientas solo funcionan ahí](../README.md#límites). En la CPU, inicia `llama-server` con `--no-repack`; el botón **Make editable** necesita `gdb`.
- `iptables` y `ss`. El servidor los usa para mantener a otros programas alejados del modelo mientras se edita.

Solo para algunas herramientas:

| Herramienta | También necesita |
|---|---|
| Editar K-quants (Q4_K, Q5_K...) y de Q4_0 a Q5_1 | `libggml-base.so` de llama.cpp |
| Ver qué expertos usó una pregunta, en el Weight editor | `gdb` |
| Pulse y las dos pestañas Trace | `gdb` y un compilador de C (`gcc` o `clang`) |
| Debugger | Gufo compilado con [este parche](../../../engine/gufo-debugger) |
| Partial load: mover capas, grabar expertos | Gufo compilado con [este parche](../../../engine/gufo-residency) |
| Pestañas Trace, Agent sandbox | `systemd` |
| Agent sandbox | Un programa de agente |

## Instalar

```sh
git clone https://github.com/Aero-by-AI/live-weights
cd live-weights
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Iniciar

Carga primero tu modelo. Después:

```sh
sudo venv/bin/python -u live_weights_server.py
```

El panel está en el puerto 8198. Con `llama-server`, el panel lee el puerto en la línea de comandos del motor (8080 si no se indica ninguno). Con Gufo, la API del modelo se espera en `127.0.0.1:8091`; si la tuya es distinta, cambia `MODELO_API` en `live_weights_server.py` y `PORTA_MODELO` en `sandbox.py`.

## Quién puede editar

Esta es la parte que sorprende a la gente. Un navegador **en la misma máquina que el modelo puede mirar, pero no editar**. El propio modelo podría estar funcionando ahí como agente, así que el servidor no da por hecho que las solicitudes locales sean tuyas. Un túnel SSH también cuenta como local.

Hay dos formas de editar:

1. **Desde otro equipo.** Autoriza su red al iniciar el servidor y luego abre `http://MACHINE:8198/` desde allí:
   ```sh
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py
   ```
   Cualquier otro equipo de las redes que indiques puede editar, sin contraseña. Incluye solo redes de confianza, o una única dirección como `192.168.1.20/32`.
2. **Desde un script en la misma máquina,** con la clave de propietario. Consulta la [guía de la API](api.md#quién-puede-llamar-a-qué).

Por defecto solo puede conectarse la propia máquina, así que una instalación nueva te deja mirar y no cambia nada.

## Tu primera edición

1. Abre el panel desde el otro equipo. La cabecera muestra el modelo, cuántos tensores se pueden editar y qué está editado ahora.
2. En **Weight editor**, escribe una pregunta en **Test on the model** y envíala. Recuerda la respuesta.
3. Escribe `ffn_down_shexp` en el filtro y elige una capa del centro del modelo.
4. Elige **multiply by**, `0.5`, en **whole tensor**, y haz clic en **Apply**.
5. Haz otra vez la misma pregunta. No hace falta recargar.
6. Haz clic en **Undo** o en **Restore this tensor**. La cabecera debería mostrar 0 tensores editados.

Mientras algún peso difiera del archivo, los demás programas de la máquina no pueden acceder al modelo. El puerto se vuelve a abrir un momento después de restaurarlo todo.

## Deshacer, siempre

| Quieres | Usa |
|---|---|
| Volver un paso atrás | **Undo**. Conserva las últimas 40 operaciones, de hasta 256 MB cada una |
| Devolver un tensor a su estado original | **Restore this tensor** |
| Devolverlo todo a su estado original | **Restore all** |
| Comprobar que todo volvió | **Check restore**, en el Weight editor. Informa por separado de los pesos, las respuestas del modelo y el estado guardado del panel. Para las respuestas, haz clic una vez en **Save reference** antes de editar |
| Empezar de cero, pase lo que pase | Recarga el modelo. Las ediciones solo viven en su memoria |

Solo se escribe en el archivo GGUF si usas **Export to the GGUF**.

## Mantenerlo en ejecución

[`deploy/live-weights.service`](../../../deploy/live-weights.service) es una unidad systemd de ejemplo. Ajusta las rutas y `PESOS_REDES`, cópiala a `/etc/systemd/system/` y habilítala.

## Configuración

| Variable | Valor por defecto | Significado |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Redes que pueden abrir el panel, separadas por comas |
| `PESOS_GGML` | ninguno | Ruta a `libggml-base.so`. También se puede colocar en `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Instrucciones que se dan al agente en el sandbox |
| `PESOS_AGENTE` | `claude` en el PATH | Programa de agente que se ejecuta en el sandbox |
| `PESOS_API` | `http://127.0.0.1:8198/api/` | Dónde encuentra `mcp_server.py` el panel |
| `PESOS_EXPORTS` | `exports/` | Dónde se guardan las copias exportadas del modelo |
| `LIVE_WEIGHTS_URL` | ninguno | Dirección del motor, cuando el panel no puede llegar a él por su propio puerto (un contenedor, otra máquina). Si el proceso del motor no está en esta máquina, puedes hacer preguntas, pero no editar |
| `LIVE_WEIGHTS_START` | ninguno | Comando que arranca el modelo, como `systemctl start my-model`. **Prepare for editing** lo ejecuta cuando el modelo está parado. Sin él, arrancas tú el modelo |
| `LIVE_WEIGHTS_MODEL` | ninguno | Nombre del modelo que se envía al motor, en lugar del que este indica |
| `LIVE_WEIGHTS_API_KEY` | ninguno | Clave de API del motor, si la pide |
| `HF_TOKEN` | ninguno | Token de Hugging Face, para modelos de acceso restringido en **Fine-tune changes**. Solo se envía a huggingface.co |

Siguiente: [qué hace cada pestaña](tabs.md).
