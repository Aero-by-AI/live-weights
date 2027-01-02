[English](../../../docs/tabs.md) · [中文](../../zh/docs/tabs.md) · [हिन्दी](../../hi/docs/tabs.md) · **Español** · [العربية](../../ar/docs/tabs.md) · [Hrvatski](../../hr/docs/tabs.md) · [Български](../../bg/docs/tabs.md) · [Italiano](../../it/docs/tabs.md) · [Deutsch](../../de/docs/tabs.md)

# Las pestañas

Volver a la [documentación](README.md). Para poder editar, lee antes [quién puede editar](getting-started.md#quién-puede-editar).

Solo un trabajo a la vez puede usar los pesos, en todo el panel. Si hay otro en marcha, el rechazo indica cuál es y desde cuándo.

**Prepare for editing**, en la parte superior del panel, comprueba cinco cosas en orden: los pesos están libres, el modelo está en marcha, sus tensores están en la GPU, los pesos han vuelto al original y el puerto está abierto a los demás programas. Se detiene en la primera que falla y dice por qué. Deshace cualquier edición que esté activa.

| Pestaña | ¿Cambia los pesos? | ¿Sigue activa al terminar? |
|---|---|---|
| [Weight editor](#weight-editor) | Sí | Sí, hasta que deshagas |
| [Targeted answer edit](#targeted-answer-edit) | Sí | Mientras el interruptor esté activado |
| [Steering directions](#steering-directions) | Sí | Mientras el interruptor esté activado |
| [Expert pruning](#expert-pruning) | Sí | Mientras el interruptor esté activado |
| [Edit presets](#edit-presets) | Sí | Mientras el interruptor esté activado |
| [Persistent edits](#persistent-edits) | Después de una recarga | Sí |
| [Pulse](#pulse) | Durante la búsqueda | No |
| [Validation](#validation) | Mientras juzga | No |
| [Outlier scan](#outlier-scan) | Mientras prueba | No |
| [State map](#state-map) | Mientras mide | No |
| [Tensor names](#tensor-names) | Mientras mide | No |
| [Partial load](#partial-load) | Llena o vacía un esqueleto | Sí |
| [Debugger](#debugger) | No, cambia el estado de una respuesta | No |
| [Activation trace](#activation-trace) | Solo al comparar una edición con el original | Tu edición se vuelve a poner |
| [Trace comparison](#trace-comparison) | No | No |
| [Agent sandbox](#agent-sandbox) | Mientras prueba | No |
| [Attention heads](#mirar-una-respuesta), [Layer translator](#mirar-una-respuesta), [Creativity](#mirar-una-respuesta), [Make a circuit](#mirar-una-respuesta) | No, trabajan sobre una segunda copia del modelo | No |
| [Answer grid](#mirar-una-respuesta), [Expert board](#mirar-una-respuesta), [Word circuit](#mirar-una-respuesta), [Subjects](#leer-el-modelo) | No | No |
| [Las pestañas que leen el archivo](#leer-el-modelo) | No | No |
| [Fix an answer](#hacer-una-edición) | Mientras busca | Solo si cargas lo que guardó |
| [Compare and repair](#hacer-una-edición) | Cuando copias | Sí, hasta que deshagas |
| [Damage map](#medir-una-edición), [Effect test](#medir-una-edición), [Edit strength](#medir-una-edición), [Two edits together](#medir-una-edición), [Tensors behind the effect](#medir-una-edición), [Restore by layer](#medir-una-edición) | Mientras miden | No |

Aún no se han ejecutado todas las pestañas con Qwen4: Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load y el Agent sandbox se construyeron y midieron con un modelo anterior. Consulta [Límites](../README.md#límites).

Algunas preguntas integradas están en portugués, porque las mediciones dependen de su redacción exacta. Puedes escribir las tuyas en cualquier idioma.

## Weight editor

El editor de pesos: ve y cambia los números de cualquier tensor al que llegue el panel.

1. Filtra la lista por nombre y elige un tensor. **Image** muestra la matriz entera; **Numbers** muestra una fila.
2. Elige una operación (multiplicar por, fijar en, sumar, ruido) y dónde: la fila, el bloque, el tensor entero o los resultados de la búsqueda.
3. Haz clic en **Apply** y luego haz una pregunta en **Test on the model**.

También aquí:

- **Search:** encuentra valores por tamaño o rango, y acota con **Next search**. **Changed** encuentra lo que difiere del archivo.
- **Turn off this expert** y **Copy another one here**, en los tensores de expertos: apagar este experto y copiar otro en su lugar.
- **Activation of the last question:** los expertos que usó la pregunta, una fila por capa.
- **Concepts:** escribe frases sobre un tema y frases sobre otras cosas. Encuentra los expertos que solo usa el tema y te deja escalarlos.
- **Save current edit:** guarda la diferencia con el archivo, para cargarla más tarde. Una edición solo se carga en el modelo en el que se hizo.
- **Export to the GGUF:** escribe la edición en un archivo del modelo, en el lugar de cada tensor editado. Elige una copia nueva, una copia que ya exportaste o el propio archivo cargado. En este último caso, lo que había en el archivo se guarda como una edición, para que puedas volver atrás. Una copia nueva ocupa en disco lo mismo que el modelo. Desactiva **Persistent edits** antes de cargar un archivo exportado, o la edición se aplicará dos veces. En Qwen4 solo se ha probado la copia nueva: abierta en Gufo, dio las mismas respuestas que el modelo editado en memoria.

## Targeted answer edit

Edición de una respuesta concreta: haz que el modelo dé otra respuesta a una pregunta.

1. Escribe la pregunta y la respuesta nueva, y haz clic en **Swap**. Funciona mejor con respuestas de una palabra y tarda alrededor de un minuto y medio por cada fragmento de la palabra nueva.
2. Usa el interruptor **On** para activarlo o desactivarlo.
3. **Ask** compara cualquier pregunta con y sin los intercambios.
4. El conjunto de control muestra qué otras respuestas se movieron.

Edita filas de la matriz de salida. Consulta el [ejemplo resuelto](../../../examples/answer-swap/README.md).

## Steering directions

Direcciones de steering: impulsa una palabra solo en un tipo de situación, como "cuando se pide una respuesta en inglés".

1. Ponle nombre al área. Escribe la frase que mete una pregunta dentro de ella y la que la deja fuera.
2. Indica la palabra que quieres impulsar. Tiene que ser un solo token.
3. Escribe al menos 4 preguntas; 8 funcionan bien. Cada una tarda unos 3 minutos en medirse.
4. Haz clic en **Map area**, luego usa su interruptor y pruébala con preguntas nuevas.

Los intercambios y las áreas no pueden estar activados a la vez.

## Pulse

Búsqueda de la edición mínima: encuentra la edición más pequeña que lleva al modelo a una respuesta dada y mira cómo avanza la búsqueda.

1. **Question** y **Right answer.** La pregunta y la respuesta correcta. Empieza con las palabras que el modelo usa hoy y cambia solo el punto donde se equivoca.
2. **Right when it says** y **Wrong when it says:** unas pocas palabras, separadas por comas, que indican que la respuesta es correcta o incorrecta. Con una basta. Sin ellas, nada comprueba la respuesta escrita.
3. **Also check:** hasta 14 preguntas, una por línea, que no deben estropearse. Después de `|` van las palabras de una respuesta correcta y, después de otro `|`, las de una incorrecta:
   ```
   What is the capital of Australia? | Canberra | Sydney
   ```
4. **Walk** solo lee. Muestra la probabilidad de cada palabra y dónde se aparta el modelo del camino.
5. **Pulse** busca, compara el resultado con controles aleatorios y devuelve los pesos a su estado original.

El resultado se guarda como un caso. **Start from** empieza una búsqueda nueva a partir de uno guardado. En las [16 reglas](minimal-edit-rules.md) se explica cómo elegir una buena pregunta.

**Save edit**, debajo del resultado, guarda la edición en la lista del Weight editor, con la fuerza de la búsqueda o con otra entre 0,25 y 8. No toca el modelo cargado.

Solo Qwen4 en Gufo.

## Validation

Validación: a una edición la juzga alguien distinto de su autor, código corriente.

1. Elige un intercambio o un área.
2. Rellena tres listas: preguntas que deben cambiar, similares que no deben cambiar y generales que no deben cambiar.
3. Fija los límites. Por defecto debe cambiar al menos el 90% de los objetivos y puede cambiar como máximo el 5% de cada una de las otras listas.
4. Haz clic en **Judge**.

Tres de cada 10 preguntas quedan reservadas. Solo se ejecutan si las demás pasan, y solo una vez. Para volver a juzgar, escribe otras nuevas.

## Edit presets

Ediciones predefinidas: ediciones publicadas que se aplican con un clic, cada una medida frente al original y frente a una dirección aleatoria.

El único preset incluido se hizo para un modelo anterior de 48 capas. Edita las capas 44 y 45, así que no sirve para Qwen4-35B-A3B, que tiene 40. Añade los tuyos a `RECEITAS` en `tabs.py`.

## Expert pruning

Poda de expertos: apaga partes enteras del modelo y conserva el corte solo mientras las sumas sigan saliendo bien.

No se incluye ningún perfil. [`experiments/pruning_search.py`](../../../experiments/pruning_search.py) los busca en tu modelo y escribe `experiments/corte2.json`, que es lo que lee la pestaña. Necesita la clave de propietario y tarda mucho tiempo.

## Persistent edits

Ediciones persistentes. Las ediciones desaparecen cuando el modelo se recarga. Marca aquí intercambios, áreas, presets o un perfil de poda, activa la pestaña, y el panel los vuelve a poner después de cada carga. Desactivado por defecto. Las ediciones hechas a mano en el Weight editor no están en la lista: esas guárdalas y cárgalas.

## Outlier scan

Búsqueda de valores atípicos: encuentra matrices que valga la pena editar.

1. **Measure the intact model** mide el modelo intacto con las preguntas, para que sepas dónde falla.
2. **Scan the weights** explora los pesos. Lee el archivo, no el modelo, y marca las matrices en las que destaca una dirección.
3. **Test** prueba una candidata. Quita esa dirección y compara con una aleatoria.
4. Ponle un nombre según el efecto medido.

Escribe tus propias preguntas así: `[group] question => correct number`.

## State map

Mapa de estados: cada pregunta medida es un punto. Los puntos cercanos dejaron al modelo en estados similares. Haz clic en uno para ver sus vecinos o para intercambiar su respuesta. Se va llenando a medida que usas Targeted answer edit y Steering directions.

## Tensor names

Nombres de los tensores: da a cada tipo de tensor un nombre legible según lo que se rompe cuando se pone a cero. **Measure and name by the rules** usa reglas fijas; **Let the model name the missing ones** le pide al modelo los que faltan. Un nombre que escribas tú nunca se reemplaza. Los demás programas pierden el acceso al modelo mientras dura el proceso.

## Partial load

Carga parcial: elige cuánto del modelo se queda en la VRAM, mira qué expertos usa o empieza con una copia casi vacía y trae solo algunos pesos. Tiene [su propia guía](partial-load.md).

## Debugger

Depurador: detén el modelo en una capa, en mitad de una palabra.

1. Escribe una pregunta y haz clic en las capas donde debe detenerse. Puedes añadirlas o quitarlas durante la respuesta.
2. Haz clic en **Run.** Cuando se detiene, aparece el estado de esa capa.
3. Multiplícalo, ponlo a cero, cambia un valor, o cópialo de una parada y pégalo en otra. **Undo** devuelve el original.
4. **Next layer** ejecuta una más. **Continue** sigue hasta la próxima parada.

Al final ves la respuesta con las paradas junto a la respuesta sin ellas. Necesita un [motor parcheado](../../../engine/gufo-debugger/README.md), sin MTP.

## Activation trace

Traza de activaciones: haz una pregunta y sigue cada palabra a través de las capas.

1. Escribe la pregunta y haz clic en **Ask**. Cada palabra se convierte en una línea, de la primera capa a la última, mientras el modelo responde.
2. Haz clic en una palabra y mueve el control de capas, o pulsa ▶. Ves qué diría el modelo si se detuviera en esa capa, cuándo aparece la palabra final y qué expertos usó.
3. **See what decided** mide qué aportó cada capa a una palabra.
4. Con una edición activa, **Compare with the original** muestra qué capas cambió, y **Run until the change** se detiene en la primera palabra y capa en la que difieren los expertos. Ambos quitan la edición un momento y la vuelven a poner.

Solo Qwen4 en Gufo. Necesita `gdb`, un compilador de C y `systemd`. Cada paso se repite hasta capturar todas las capas, así que es más lento que una respuesta normal. Los botones de los pasos 3 y 4 pasan sus pruebas con un modelo simulado, pero esta copia no los ha ejecutado con el real.

## Trace comparison

Comparación de trazas: las mismas palabras, dibujadas sobre los tensores. Cada nube es un tensor en una capa y cada punto es una fila, o un experto si eliges el router.

1. Elige un tipo de tensor. La primera vez, las nubes se dibujan en segundo plano a partir del archivo GGUF.
2. Haz una pregunta con **Ask**. La línea muestra el camino de una palabra de capa en capa, y los puntos amarillos son las filas que más ilumina.
3. **Open in the editor** te lleva a ese tensor.

## Agent sandbox

Sandbox para agentes: deja que un modelo proponga ediciones de sí mismo mientras código corriente mide y decide.

1. **Calibrate** encuentra el nivel de cada tarea en el que el modelo acierta más o menos la mitad. **Measure the original** fija la línea base.
2. **Prepare sealed set** y **Run controls**: preparar el conjunto sellado y ejecutar los controles. Las preguntas selladas nunca se le muestran al agente.
3. **Start conversation** abre una sesión en la jaula, con un límite de tiempo. El agente no tiene red ni acceso a tus archivos, solo una compuerta hacia el modelo y los pesos.
4. Cada edición necesita antes una hipótesis y un pronóstico. El código la aplica, la mide, devuelve los pesos a su estado original y puntúa el pronóstico.
5. **Confirm on sealed set** da el veredicto final sobre una edición.

También puedes probar una edición tuya con **Triage** o lanzar la búsqueda a ciegas. **Try to break out of the cage** comprueba el aislamiento en tu máquina. Ninguna edición ha superado todavía la prueba sellada.

## Mirar una respuesta

Estas pestañas comparten la pregunta que escribes en la parte superior del panel.

- **Answer grid:** cada columna es una palabra de la respuesta y cada fila, una capa. El color es la probabilidad de la palabra que salió.
- **Expert board:** los expertos que encendió cada palabra, capa por capa. Haz clic en uno para ver en qué otras palabras trabajó.
- **Word circuit:** para una palabra, qué capas empujaron hacia ella y cuáles empujaron hacia la segunda opción.
- **Attention heads:** escribe una frase y haz clic en **Scan**. Elige una cabeza para ver qué lee y luego mide la respuesta sin ella. Su número solo significa algo frente a las demás cabezas de la misma capa, que también se miden.
- **Layer translator:** entrena los traductores una vez, en la tarjeta **Prepare**, y luego escribe una frase y mira la siguiente palabra a la que apunta cada capa.
- **Creativity:** el modelo resuelve un acertijo de jarras de agua con y sin un empujón que se desvanece a medida que se sacia.
- **Make a circuit:** elige los sentimientos que impulsan, frenan y acompañan, y qué aporta cada evento. El gráfico muestra cuánto vive el bucle antes de que lo ejecutes. Las recetas ya preparadas están en portugués.

Las cuatro últimas usan una segunda copia del modelo en el [motor de captura](../../../engine/gufo-capture/README.md).

## Leer el modelo

- **Subjects:** qué expertos trabajan en qué tema. El modelo escribe 300 pasajes cortos, así que queda ocupado unos 44 minutos.
- **Layer tracks:** las mediciones que ya tienes, una pista por capa.
- **Twin layers:** expertos que se corresponden en capas vecinas.
- **Weight shapes:** cada tensor como una nube de puntos. El mapa del modelo entero lo dibuja `cli.py weight_shapes_calcular`.
- **MoE scanner:** explora todos los expertos del archivo y señala los que se salen de lo común.
- **Tensor map:** qué se puede editar, qué está editado y por qué el resto no se puede. **Check against the file** compara los bytes.
- **Model inspection:** vocabulario, metadatos y tensores de cualquier GGUF, y la diferencia entre dos de ellos.
- **3D architecture:** cada pieza del modelo dibujada en su capa: expertos, cabezas, enrutadores, memoria. Solo lee la cabecera del archivo. El color indica qué han medido ya las demás pestañas en ese mismo archivo, y un clic muestra los números.
- **Fine-tune changes:** qué cambió un ajuste fino de Hugging Face en su modelo base, pieza por pieza y capa por capa, sin descargar ninguno de los dos. Lee de internet y no toca el modelo cargado. El mismo programa está aparte en [finetune-diff](https://github.com/Aero-by-AI/finetune-diff).
- **Model manual:** el camino de un token a través del modelo, en el orden en que lo calcula el motor.
- **Part cards:** qué hace cada tipo de tensor. Una ficha escrita por el modelo sigue siendo un borrador hasta que la apruebas.
- **Trail map:** cuánto tiempo tiende a recordar cada cabeza de estado, solo a partir de los pesos. Es una tendencia, no una duración medida.
- **Word set:** si un grupo de palabras forma un tema para el modelo.
- **Coordinates and words:** las palabras que representa cada coordenada del estado. Solo cuentan las que superan un sorteo al azar.
- **Extra input (PLE):** qué aporta a una palabra la tabla de entrada adicional, en los modelos que la tienen.
- **Words and experts:** de una palabra a sus expertos y al revés. Ejecuta antes el MoE scanner.

Salvo Subjects, Tensor map y Fine-tune changes, estas leen el archivo en disco y no tocan el modelo en ejecución.

## Hacer una edición

- **Fix an answer:** escribe la pregunta en la que se equivoca y la respuesta correcta, otras formas de preguntar lo mismo y lo que no debe empeorar. Busca, reduce y prueba la edición, y la guarda. Si nada pasa, dice por qué. Nada queda activado en el modelo.
- **Compare and repair:** elige el archivo bueno y el modificado. La comparación solo lee el disco. Después copia los tensores que quieras al modelo cargado, mide, y deshaz si no sirvió.

## Medir una edición

Cada una de estas parte de los pesos originales y los vuelve a poner al final.

- **Damage map:** rompe un tensor cada vez y hace una serie de preguntas. Muestra dónde se rompe el modelo y si tu prueba rápida lo habría notado. **Stop** y **Continue** conservan lo ya medido.
- **Effect test:** escala hasta 6 tensores, compara con hermanos elegidos al azar y averigua a qué tipos de tensor obedece tu motor.
- **Edit strength:** la menor intensidad que cumple el objetivo. La mitad de las preguntas la elige y la otra mitad la confirma.
- **Two edits together:** cada una por separado y luego las dos, en los dos órdenes.
- **Tensors behind the effect:** va apagando mitades de una edición hasta que solo queda lo que el efecto necesita. También puede acortar la pregunta de un caso que falla.
- **Restore by layer:** con la edición activada, devuelve el estado original capa por capa, una cada vez, para ver por dónde pasa el efecto. Solo se mide la primera palabra de la respuesta, y necesita el [motor del Debugger](../../../engine/gufo-debugger/README.md).
- **Timeline:** cada escritura en los pesos, en orden.

**Lo que se ha ejecutado con un modelo real** está en [Estado actual](../README.md#estado-actual).
