[English](../../../docs/troubleshooting.md) · [中文](../../zh/docs/troubleshooting.md) · [हिन्दी](../../hi/docs/troubleshooting.md) · **Español** · [العربية](../../ar/docs/troubleshooting.md) · [Hrvatski](../../hr/docs/troubleshooting.md) · [Български](../../bg/docs/troubleshooting.md) · [Italiano](../../it/docs/troubleshooting.md) · [Deutsch](../../de/docs/troubleshooting.md)

# Solución de problemas

Volver a la [documentación](README.md).

## Iniciar y conectar

| Ves | Por qué | Haz esto |
|---|---|---|
| `Run with sudo.` | Leer otro proceso requiere root | Inícialo con `sudo` |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | No se encontró ningún `gufo serve` ni `llama-server` en ejecución con los pesos accesibles | Carga primero el modelo. En la línea de comandos, `--pid N` apunta a un proceso |
| `Process N has no --model on its command line` | La ruta del modelo se lee de ahí | Inicia el motor con `--model PATH` |
| `local network only` | Tu dirección no está en `PESOS_REDES` | Añade tu red y reinicia el servidor |
| `This operation is owner-only` | Estás en la propia máquina del modelo o en un túnel SSH hacia ella | Abre el panel [desde otro equipo](getting-started.md#quién-puede-editar) o envía la [clave de propietario](api.md#quién-puede-llamar-a-qué) |
| Menos tensores de los esperados justo después de una carga | El modelo todavía se estaba cargando | Espera y haz clic en **Refresh** |

## Editar

| Ves | Por qué | Haz esto |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | El motor no mantiene una copia directa de ese tensor en la GPU | No se puede editar. Elige otro |
| `Type X cannot be read as numbers here yet` | Ese formato necesita el cuantizador de llama.cpp | Haz que `PESOS_GGML` apunte a `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | Escribir ahí podría cambiar el archivo | Haz clic en **Make editable** |
| `Part X is already edited by Y` | Esas filas pertenecen a otra pestaña | Sigue lo que dice el mensaje: normalmente, desactivar la edición en esa pestaña |
| `The model is answering another client` | Una solicitud no terminó en 90 segundos, así que no se escribió nada | Detén el otro programa o inténtalo más tarde |
| `Could not close the model port (iptables)` | Falta `iptables` o no está permitido | Instálalo. No se escribió nada |
| `"X" touched more than 256 MB and keeps no undo` | La operación era demasiado grande para guardar una copia | Usa **Restore** |
| `This edit belongs to model X` | Las ediciones guardadas solo sirven para el modelo en el que se hicieron | Carga ese modelo |
| La respuesta no cambia | Puede que la edición sea demasiado pequeña o que el motor use su propia copia de ese tensor | Comprueba el valor en **Numbers**. Con `llama-server` en la CPU, inícialo con `--no-repack` |

## Otros programas no pueden acceder al modelo

El puerto está cerrado mientras algún peso difiera del archivo.

1. Mira el número de tensores editados en la cabecera. Haz clic en **Restore all**.
2. Si hay un interruptor activado en alguna pestaña, desactívalo.
3. Si el servidor se detuvo con el puerto cerrado, inícialo de nuevo y abre el panel: el puerto se abre en cuanto los pesos coinciden con el archivo.
4. Si el servidor no arranca, busca la regla con `sudo iptables -S OUTPUT | grep pesos-janela`. Recarga primero el modelo, para que no quede ninguna edición, y elimina esa regla.

## El modelo responde cosas sin sentido

La edición fue demasiado intensa o en un lugar sensible. **Restore all** lo recupera. Si el panel no responde, recarga el modelo.

## Leer capas y expertos

| Ves | Por qué | Haz esto |
|---|---|---|
| `install gdb` o `gdb could not attach to the engine` | `gdb` encuentra las direcciones, una vez por carga | Instálalo. Comprueba que no haya otro depurador conectado |
| `install a C compiler` | El espía de capas se compila en el primer uso | Instala `gcc` o `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse y las pestañas Trace solo conocen Qwen4 en Gufo | Usa ese modelo y una compilación de Gufo con sus símbolos |
| `another program keeps using the model` | Una lectura solo cuenta si se hizo sin nadie más usando el modelo | Detén el otro programa |
| `Before any edit the answer already has "X"` | Una de tus palabras correctas aparece en la respuesta original | Elige palabras que solo tenga una respuesta correcta |
| `The reader could not read the layers in this answer; try another question.` | Hay que capturar todas las capas de una palabra mientras el motor trabaja, y esta vez no se logró | Prueba con otra pregunta |
| `This tensor has not been drawn yet.` | Trace comparison dibuja en segundo plano | Espera y vuelve a mirar |
| `No tensor is edited now` | No hay nada que comparar con el original | Haz primero una edición |
| `The running model cannot stop at a layer` | El Debugger necesita el motor parcheado | Consulta [su README](../../../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | Inicia el motor sin MTP |

¿Otra cosa? Abre un [issue](https://github.com/Aero-by-AI/live-weights/issues) con el mensaje, la versión del motor y el nombre del archivo del modelo.
