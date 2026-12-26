[English](../../../docs/partial-load.md) · [中文](../../zh/docs/partial-load.md) · [हिन्दी](../../hi/docs/partial-load.md) · **Español** · [العربية](../../ar/docs/partial-load.md) · [Hrvatski](../../hr/docs/partial-load.md) · [Български](../../bg/docs/partial-load.md) · [Italiano](../../it/docs/partial-load.md) · [Deutsch](../../de/docs/partial-load.md)

# Carga parcial

Cómo usar la pestaña **Partial load**. Volver al [README](../README.md).

La pestaña tiene tres bloques. Los dos primeros necesitan un motor parcheado para sus funciones principales; el tercero, **Skeleton** (esqueleto), no. Un esqueleto es un GGUF disperso.

> [!NOTE]
> El parche solo existe para Gufo 0.37.0 con Qwen3.8-Flash-Next, el modelo con el que se construyó esta pestaña. Todavía no hemos usado la pestaña con Qwen4.

Lo que se ha ejecutado en un motor real, en una sola máquina: el bloque de VRAM y RAM (sacar ocho capas liberó 12.8 GiB de VRAM, con el mismo texto en todas las mediciones), la grabación y el análisis del uso de expertos (también con dos conversaciones a la vez) y la creación de un esqueleto, que salió idéntico al de una ejecución independiente anterior en la que traer todas las capas dio las respuestas del modelo completo. Traer y vaciar desde la pestaña solo se ha ejecutado, hasta ahora, en las pruebas, contra un motor falso.

**VRAM and RAM.** Ajusta **Layers in VRAM** y haz clic en **Apply**: las últimas capas pasan a la RAM, o vuelven, mientras el modelo sigue cargado. **Measure** genera 200 tokens con una pregunta fija y añade a una tabla una fila con la VRAM, la RAM libre, la velocidad y si el texto es el mismo que en la primera fila de ese modelo. Measure funciona con cualquier motor al que llegue el panel; mover capas requiere Gufo 0.37.0 compilado con el parche de [`engine/gufo-residency`](../../../engine/gufo-residency) e iniciado con `GUFO_RESIDENCY_DIR`. La pestaña encuentra esa carpeta a partir del proceso en ejecución, así que no hay nada que configurar. `GUFO_RESIDENCY_MOVABLE` define cuántas de las últimas capas se pueden mover. El panel no ve los pesos de las capas movibles: la pestaña indica cuántas son, y las demás pestañas no pueden leerlas ni editarlas mientras el control esté activado.

Si quieres un botón **Turn on** / **Turn off** para el control de memoria, crea `partial_load/motor.json` con tus propios comandos para reiniciar el motor con y sin él:

```json
{
  "ligar": ["systemctl", "restart", "my-engine-residency"],
  "desligar": ["systemctl", "restart", "my-engine"],
  "aviso": "The model reloads and stops answering for a while."
}
```

`ligar` es activar, `desligar` es desactivar y `aviso` es el texto que se muestra antes de que confirmes. Cada comando es una lista de argumentos, se ejecuta como root sin shell y debe terminar en cuanto el reinicio esté en marcha. El archivo es opcional.

**Expert use.** Este bloque muestra si unos pocos expertos hacen la mayor parte del trabajo en lo que le pides al modelo. La grabación necesita el mismo motor parcheado.

1. Haz clic en **Record**, usa el modelo como lo haces normalmente y luego haz clic en **Stop**. Para solo grabar, inicia el motor con `GUFO_RESIDENCY_MOVABLE=0`.
2. Ponle un nombre a la grabación y haz clic en **Save**. Se guarda en `partial_load/rastros/` y se analiza enseguida. **Analyze** repite el análisis con otros tamaños de caché y funciona sin el motor parcheado.
3. Lee los números según su etiqueta:
   - **measured** (medido): qué parte del trabajo hacen los expertos más usados de cada capa, cuántos expertos distintos usó cada capa y lo mismo por solicitud. "Chosen beforehand" (elegidos de antemano) elige los expertos con la primera mitad de las solicitudes y los comprueba con la segunda.
   - **estimated** (estimado): una simulación que mantiene en memoria solo N expertos por capa y lee el resto del disco. Da los fallos de caché por token, la VRAM liberada y el tiempo de lectura por token. En realidad no se mueve nada. Para el tiempo de lectura, rellena **Disk read per expert** o haz clic en **Measure the disk**.

**Skeleton (sparse GGUF).** El esqueleto: una copia del GGUF con los tensores cuantizados grandes vacíos, con el mismo tamaño aparente y muy poco espacio en disco. El motor la carga rápido, y cada tensor vacío cuenta como cero hasta que traes sus pesos.

1. Con el modelo completo en ejecución, abre **Create a skeleton** y haz clic en **Find the ones the engine converts**. Algunos motores convierten ciertos tensores al cargar, así que los bytes originales nunca están en la GPU y rellenarlos después no tendría efecto. Esos van a la lista **Stay real** y se copian completos.
2. Rellena **Real model** y **Destination folder** y haz clic en **Create skeleton**. Esto solo lee y escribe en disco. Los tensores cuantizados a partir de 1 MB quedan vacíos; puedes cambiar el límite. Deja el modelo real donde está: traer y restaurar leen de él.
3. Inicia tu motor con su comando habitual, pero apuntando al archivo del esqueleto en lugar del modelo. El panel no lo hace por ti. Si hay más de un motor en ejecución, elige este en el selector de procesos del **Weight editor**.
4. Haz clic en **Pull everything**, o elige capas y un tipo de tensor y haz clic en **Pull**. **Empty** hace lo contrario. La cuadrícula muestra qué partes están llenas. Traer o vaciar una parte que habías editado descarta la edición, y la pestaña pregunta antes.

Límites:

- Vaciar una parte desactiva lo que hace. No libera VRAM: el motor reserva todo el espacio al cargar.
- Un tensor que el motor lee del archivo bajo demanda se rellena en el propio archivo del esqueleto, así que ocupa disco y sigue lleno después de recargar. Todo lo que se trae a la GPU vuelve a estar vacío cuando el motor se recarga.
- Si vuelves a crear un esqueleto mientras un motor lo está usando, reinicia ese motor antes de traer pesos.
