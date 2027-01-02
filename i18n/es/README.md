[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · **Español** · [العربية](../ar/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../docs/banner.svg" alt="live-weights: edita los pesos de un LLM mientras está en ejecución" width="100%"></p>

<p align="center">
<img alt="estado: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="plataforma: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="formato: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="sin entrenamiento" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donar con PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat en Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**live-weights** te permite cambiar los pesos de un LLM local mientras está en ejecución. Haz una pregunta, cambia un número, vuelve a preguntar, deshaz. Sin recargar y sin entrenar, y el archivo del modelo en disco solo cambia si exportas una edición a él. Hoy funciona con Qwen4-35B-A3B, un modelo de mezcla de expertos de 35B, en una sola máquina AMD. El editor de pesos funciona con dos motores: **Gufo** y **llama.cpp** (`llama-server`).

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="El panel con el editor de pesos abierto en Qwen4" width="100%"></p>
<p align="center"><sub>El panel con Qwen4. Izquierda: todas las herramientas, agrupadas por etapa del trabajo. Centro: los tensores y los números de uno de ellos, listos para editar. Derecha: pregunta al modelo y compara el antes y el después.</sub></p>

<p align="center"><img src="../../docs/architecture.svg" alt="Arquitectura: el navegador, una IA por MCP y el agente en el sandbox llegan al servidor, que pregunta al modelo en ejecución y escribe pesos en su memoria; toda restauración sale del archivo GGUF" width="100%"></p>

[Qué puedes hacer](#qué-puedes-hacer) · [Debugger](#debugger) · [Pulse](#pulse) · [Sigue una palabra](#sigue-una-palabra-a-través-del-modelo) · [El modelo se editó a sí mismo](#el-modelo-se-editó-a-sí-mismo) · [Inicio rápido](#inicio-rápido) · [Estado actual](#estado-actual) · [Hallazgos](#hallazgos-técnicos)

> [!WARNING]
> El servidor se ejecuta como **root** y escribe en la memoria de otro proceso. Una escritura incorrecta puede romper el modelo cargado hasta que lo restaures o lo recargues. Mantén el puerto dentro de una red de confianza.

<a id="about-the-method"></a>

## Sobre el método: experimentación exploratoria

Los estudios y las pruebas de este repositorio se hacen por *experimentación exploratoria*: parten de un concepto inicial, no de la teoría ya hecha, y siguen lo que muestran los experimentos. No se puede llegar a un lugar completamente nuevo con un manual que ya dice cómo es el camino y cómo funciona.

Por eso encontrarás nombres fantasiosos y analogías en medio de partes científicas, a veces para cosas que ya tienen un nombre técnico. Aquí, por ejemplo, un *skeleton* (esqueleto) es un GGUF disperso, la *cage* (jaula) es un sandbox y los *layer twins* (gemelos de capa) son expertos de capas distintas que se corresponden entre sí. El nombre muestra cómo se exploró la idea. Lo que sostiene cada resultado son las mediciones, los controles y los límites escritos junto a él.

## Por qué

Probar una idea sobre los pesos de un modelo suele implicar editar el checkpoint, convertirlo, cuantizarlo y volver a cargarlo. Aquí el modelo sigue cargado y cambias los números donde ya están.

- **Rápido:** vuelves a preguntar justo después de editar, sin recargar.
- **Reversible:** cualquier tensor, o todos, se puede restaurar desde el archivo en disco. **Check restore** compara los pesos con ese archivo.
- **Honesto con la cuantización:** cada escritura se guarda en el formato propio del tensor (Q4_K, Q5_1, Q8_0...), y el editor muestra cuánto se aleja el valor guardado del que pediste.
- **Listo para conservar:** **Export to the GGUF** escribe solo los tensores editados en una copia del modelo, o en el propio archivo. Sin convertir y sin volver a cuantizar.

## Qué puedes hacer

El panel tiene 48 herramientas, en el orden del trabajo. Todas comparten la pregunta que escribes arriba. [Las pestañas](docs/tabs.md) explica cada una.

| Etapa | Para qué sirve | Herramientas |
|---|---|---|
| **Preguntar** (Ask) | Sigue una respuesta a través de las capas: la probabilidad de cada palabra, los expertos que usó, en qué se fija cada cabeza de atención, qué capas decidieron | Activation trace, Answer grid, Expert board, Word circuit, Attention heads, Layer translator, Creativity, Make a circuit, Trace comparison |
| **Región** (Region) | Encuentra en qué parte del modelo destaca un tema o una medida | Subjects, State map, Layer tracks, Twin layers |
| **Pieza** (Part) | Lee y edita los números de un tensor, ve los pesos como formas, explora todos los expertos, lee lo que dice el archivo | Weight editor, Outlier scan, Weight shapes, MoE scanner, Trail map, Tensor names, Part cards, Model manual, Model inspection, 3D architecture, Fine-tune changes, Tensor map, Word set, Extra input (PLE), Coordinates and words, Words and experts |
| **Editar** (Edit) | Pasa de una respuesta incorrecta a una edición pequeña y probada, cambia una respuesta por otra, dirige el modelo, poda, copia tensores de un archivo bueno | Fix an answer, Compare and repair, Targeted answer edit, Steering directions, Expert pruning, Edit presets, Pulse |
| **Aprobar** (Approve) | Mide una edición: si tiene efecto, qué intensidad debería tener, qué la sostiene, si supera las preguntas reservadas | Validation, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer |
| **Conservar** (Keep) | Vuelve a aplicar las ediciones elegidas cuando el modelo se recarga y ve cada escritura en orden | Persistent edits, Timeline |
| **Laboratorio** (Lab) | Detén el modelo en mitad de una palabra, carga solo una parte, dáñalo a propósito, déjalo trabajar sobre sus propios pesos | Partial load, Agent sandbox, Debugger, Damage map |

Lo que exploras se guarda y aparece en los dibujos: los resultados de Trail map, Twin layers y MoE scanner se convierten en pistas en **Layer tracks** y en colores en **Weight shapes**.

<p align="center"><img src="../../docs/layer-tracks-qwen4.png" alt="Layer tracks con Qwen4: una pista por medida, a lo largo de las 40 capas" width="100%"></p>
<p align="center"><sub>Layer tracks: las medidas guardadas de Qwen4, una pista para cada una, a lo largo de sus 40 capas.</sub></p>

El Agent sandbox convierte esto en un banco de pruebas para la **automejora recursiva**. El modelo propone una edición de sí mismo y pronostica el resultado; la edición se aplica, se mide y se guarda para el siguiente intento. Código corriente decide si algo mejoró. El modelo nunca se califica a sí mismo.

## Debugger

Puntos de interrupción para un modelo de lenguaje. El Debugger se conecta desde fuera a un motor que ya está en ejecución, como gdb, y actúa sobre la respuesta mientras se está calculando:

- **Detén** el modelo después de cualquier capa, en mitad de una palabra, con la pasada sin terminar.
- **Lee y cambia** el estado en esa capa: multiplícalo, cambia valores sueltos, cópialo a otra parada, deshaz.
- **Avanza** una capa o **continúa** desde el mismo punto. La pasada retenida sigue adelante; no se vuelve a ejecutar.
- **Compara** con la misma pregunta ejecutada sin detenerse. Si no cambias nada, las dos respuestas deben ser iguales.

Hasta donde sabemos, es el primero que detiene un forward pass, te deja cambiar el estado, avanza una capa y reanuda, todo desde fuera: revisamos 16 depuradores y herramientas similares y no encontramos ninguno que haga las cuatro cosas.

Gufo debe compilarse con el parche de [`engine/gufo-debugger`](../../engine/gufo-debugger). En Qwen4-35B-A3B recortado a 4 capas, detenerse y continuar dio una respuesta idéntica bit a bit. El modelo completo, detenido en la capa 20, hizo lo mismo en 300 de 300 textos. Las demás pruebas se hicieron solo con el modelo recortado. El [README del parche](../../engine/gufo-debugger/README.md#what-we-tested) recoge todos los resultados.

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="La pestaña Pulse con Qwen4: dos respuestas cruzan las 40 capas y luego las capas se exploran y se editan una a una" width="100%"></p>
<p align="center"><sub>Reproducción de una ejecución grabada con Qwen4, acelerada y acortada. Cada línea es una palabra que cruza las 40 capas. Esta ejecución terminó sin ninguna edición aprobada: ninguna parte consiguió una respuesta correcta con solidez.</sub></p>

Escribes una pregunta y la respuesta correcta. Pulse encuentra dónde el modelo se aparta de esa respuesta y busca la edición más pequeña que la recupera:

- **Walk:** el modelo recorre la respuesta correcta palabra por palabra y luego la suya. Esta parte solo lee.
- **Pulse:** explora las capas, empieza donde tocarlas ayuda más y en cada una conserva solo lo que supera a un control aleatorio.
- **Decidir:** busca la parte más pequeña cuya respuesta escrita es correcta, también con la intensidad un 10% por encima y por debajo, y la compara con 10 perturbaciones aleatorias.
- **Devolver:** los pesos vuelven a los originales y el resultado se guarda como un caso que puedes volver a abrir.

Necesita Gufo con Qwen4-35B-A3B, `gdb` y un compilador de C. El motor no necesita ningún parche. Consulta [qué probamos](../../engine/layer-spy/README.md#what-we-tested).

## Sigue una palabra a través del modelo

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Una palabra de una respuesta en vivo, seguida a través de las 40 capas de Qwen4" width="100%"></p>

Una palabra de una respuesta en vivo, en la pestaña **Trace comparison**. Cada nube es el mismo tensor en una capa, los puntos amarillos son las filas que la palabra más ilumina y la línea es su camino de capa en capa.

## El modelo se editó a sí mismo

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 editó cuatro de sus propias capas mientras estaba en ejecución: antes no da ninguna cifra de muertes de la Gran Hambruna China; después, sí" width="100%"></p>

A Qwen4 le dimos [16 reglas escritas](docs/minimal-edit-rules.md) y las herramientas de este panel, y lo dejamos trabajar sobre sus propios pesos. Eligió la pregunta, exploró sus 40 capas y se decidió por una edición de las capas 20 a 23. Un script se limitó a ejecutar cada paso y a registrarlo.

- **Antes y después:** cuando se le pregunta, con el pensamiento desactivado, cuántas personas murieron en la Gran Hambruna China, el original no da ninguna cifra. El modelo editado responde que las fuentes oficiales chinas citan "de 15 a 20 millones de muertes en exceso".
- **Frente a controles:** en 12 formulaciones de la pregunta, su edición dio un número de muertes en 6, las direcciones tomadas de preguntas sin relación en 2 de 120 respuestas, las aleatorias en 3 de 60 y el modelo original en ninguna.
- **No añade un dato que faltara:** con el pensamiento activado, el original ya da el número de muertes en las 12 formulaciones.
- **Sin coste visible en matemáticas:** con el pensamiento activado, tanto el modelo original como el editado resuelven 130 de los 134 problemas más difíciles de MATH-500. Una pérdida de menos de unos 6 problemas no se notaría.
- **Empeoró algunas respuestas:** de otras 12 preguntas sobre temas censurados, dos contaron más, dos dieron más detalles con errores nuevos y dos empeoraron. La cifra también cambia con la intensidad de la edición.

Es un solo caso, no un benchmark. El script, los registros completos, las pruebas posteriores y la ejecución anterior que no superó el control aleatorio están en [`examples/self-edit`](../../examples/self-edit).

## Inicio rápido

Necesitas Linux, root, Python 3 y un modelo GGUF que ya esté en ejecución en **Gufo** o en **llama.cpp** (`llama-server`). El panel encuentra por sí solo el motor en ejecución. Hasta ahora, la mayor parte del trabajo se hizo con Gufo; en [Límites](#límites) se indica qué herramientas lo necesitan. Nadie ha seguido todavía estos pasos desde un clon nuevo, así que cuenta con tener que ajustarlos.

1. Instala:
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. Inicia el servidor. La edición funciona desde un navegador en **otro equipo**, así que autoriza su red en `PESOS_REDES`. Incluye solo redes de confianza: no hay contraseña. Para editar tensores K-quant como Q4_K, haz que `PESOS_GGML` apunte al `libggml-base.so` de llama.cpp:
   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. Desde ese equipo, abre `http://MACHINE:8198/`, ve a **Weight editor**, elige un tensor, cambia un valor y haz una pregunta. **Restore this tensor** lo deshace. En la propia máquina del modelo, el panel lo muestra todo pero rechaza las ediciones.

Las pestañas **Pulse** y **Trace** también necesitan `gdb` y un compilador de C (`gcc` o `clang`) instalados. La primera vez que una de ellas lee un modelo recién cargado, pausa el motor durante un segundo, aproximadamente.

Con `llama-server`, el panel lee el puerto en la línea de comandos del motor (8080 si no se indica ninguno). Con Gufo, la API del modelo se espera en `127.0.0.1:8091`; si la tuya es distinta, cambia `MODELO_API` en `live_weights_server.py` y `PORTA_MODELO` en `sandbox.py`.

<details>
<summary><b>Línea de comandos, sin el panel</b></summary>

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```
</details>

<details>
<summary><b>Dejar que el modelo se edite a sí mismo o conectar un agente</b></summary>

- **En el sandbox:** abre la pestaña **Agent sandbox**, calibra las tareas, prepara el conjunto sellado, ejecuta los controles e inicia una conversación. En pantalla, el sandbox se llama *cage* (jaula). Usa `systemd-run`, `iptables` y una CLI de agente que habla con el modelo local.
- **Fuera del sandbox:** registra `mcp_server.py` como servidor MCP por stdio. Ahí, un agente solo puede leer y medir; las ediciones se rechazan.
</details>

<details>
<summary><b>Configuración</b></summary>

| Variable | Valor por defecto | Significado |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Redes que pueden acceder al panel, separadas por comas |
| `PESOS_GGML` | (ninguno) | Ruta a `libggml-base.so`; también se puede colocar en `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Archivo de skill que se copia al sandbox |
| `PESOS_AGENTE` | `claude` en el PATH | Programa de agente que se ejecuta dentro del sandbox |
| `PESOS_MODELS` | `~/models` | Carpetas con tus archivos GGUF, separadas por `:` |
| `LIVE_WEIGHTS_URL` | (ninguno) | Dirección del motor, cuando el panel no puede llegar a él por su propio puerto (un contenedor, otra máquina). Si el proceso del motor no está en esta máquina, puedes hacer preguntas, pero no editar |
| `LIVE_WEIGHTS_START` | (ninguno) | Comando que arranca el modelo, como `systemctl start my-model`. **Prepare for editing** lo ejecuta cuando el modelo está parado. Sin él, arrancas tú el modelo |
| `LIVE_WEIGHTS_MODEL` | (ninguno) | Nombre del modelo que se envía al motor, en lugar del que este indica |
| `LIVE_WEIGHTS_API_KEY` | (ninguno) | Clave de API del motor, si la pide |
| `PESOS_ENGINE_SOURCES` | (ninguno) | Carpetas con el código fuente de los motores, separadas por `:`. Part cards busca ahí la línea que usa un tensor |
| `PESOS_FEELINGS` | `circuit_maker/states` | Carpeta con los estados capturados a partir de los cuales Make a circuit construye sus direcciones. No están en el repositorio |
| `PESOS_CAPTURE_ENGINE`, `PESOS_CAPTURE_MODEL` y otras | (ninguno) | El motor de captura: consulta [su README](../../engine/gufo-capture/README.md#tell-the-panel-where-it-is) |

En el primer arranque, el servidor crea una clave de propietario en `/etc/pesos-vivo/pesos-dono.chave`, que solo root puede leer. Las rutas que dejan una edición activada la exigen. [`deploy/live-weights.service`](../../deploy/live-weights.service) es una unidad systemd de ejemplo.
</details>

## Cómo funciona

<p align="center"><img src="../../docs/how-it-works.svg" alt="Diagrama: el modelo en ejecución, el servidor de live-weights, el panel, el archivo GGUF, el sandbox y el evaluador" width="100%"></p>

1. El servidor encuentra el proceso del modelo y asocia los tensores del archivo GGUF con sus direcciones en la memoria de la GPU.
2. Lee y escribe en esas direcciones a través de `/proc/<pid>/mem`, mientras el modelo sigue respondiendo.
3. Para deshacer, vuelve a copiar los bytes originales desde el archivo.

Qué hace cada archivo: [`docs/files.md`](docs/files.md).

## Estado actual

- **Un modelo, una máquina.** Trabajamos con Qwen4-35B-A3B (Q8_0) y Gufo 0.42. El editor llega a 648 de sus 882 tensores.
- **Ninguna edición ha producido todavía una mejora que sobreviviera a la prueba sellada.** Lo que funciona hoy es mirar dentro de un modelo en ejecución, cambiarlo y probar una idea al momento.
- **Esta copia pública** pasó sus pruebas con modelos simulados. Las ejecuciones de abajo se hicieron con nuestra propia copia. Si una herramienta no aparece en la tabla, es que no se le ha confirmado una ejecución real para esta lista.

| Ejecutado con | Herramientas |
|---|---|
| **El Qwen4 completo** | Weight editor, Pulse, Activation trace, Trace comparison, Outlier scan, Tensor names, Attention heads, Damage map, las mediciones en las que se basa Layer translator |
| **El archivo de Qwen4, sin el modelo en ejecución** | Model inspection, 3D architecture, Coordinates and words, Twin layers, Trail map, MoE scanner, Weight shapes, Layer tracks |
| **Qwen4 recortado a 4 capas** | Debugger. En el modelo completo solo se probó una parada, en la capa 20 |
| **llama.cpp (`llama-server`)** | Weight editor, con Qwen3-4B en la GPU (Vulkan) y un modelo de prueba diminuto en la CPU. Compare and repair, con Qwen3-4B en la CPU |
| **Otro modelo** | Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load y Agent sandbox, con el modelo anterior, Qwen3.8-Flash-Next |
| **Solo modelos simulados** | Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity, Make a circuit; en Activation trace, "Compare with the original", el punto de interrupción por expertos y "See what decided" |

## Límites

- **No todos los tensores se pueden editar.** El motor debe mantener los pesos en memoria de la GPU mapeada en su propio proceso. Si `llama-server` lee el archivo mediante mmap, haz clic primero en **Make editable**.
- **Algunas herramientas solo funcionan con Gufo:** Pulse, las pestañas Trace, Answer grid, Expert board, Word circuit, Subjects, las herramientas que necesitan un motor con parche (más abajo) y, en Weight editor, los expertos de la última pregunta y los conceptos. Pulse y las pestañas Trace solo leen Qwen4-35B-A3B en Gufo 0.42.0, a partir de una compilación que conserve sus símbolos. Las demás herramientas que usan el modelo en ejecución no están bloqueadas con `llama-server`, pero allí solo se han ejecutado Weight editor y Compare and repair, y Persistent edits y Agent sandbox buscan el modelo en el puerto 8091. Muchas también dan por hecho un modelo de mezcla de expertos.
- **Un efecto pertenece a las preguntas que mediste.** No señala "el experto responsable de una habilidad" ni predice la calidad de otro formato GGUF.
- **Algunas herramientas necesitan un motor parcheado:**

  | Parche | Herramientas | Para |
  |---|---|---|
  | [`engine/gufo-debugger`](../../engine/gufo-debugger) | Debugger, Restore by layer | Gufo 0.42.0 y Qwen4-35B-A3B, sin MTP |
  | [`engine/gufo-capture`](../../engine/gufo-capture) | Attention heads, Layer translator, Creativity, Make a circuit | Gufo 0.42.0. Carga una segunda copia de Qwen4: unos 38 GB de memoria de la GPU |
  | [`engine/gufo-residency`](../../engine/gufo-residency) | Partial load, para mover capas y registrar el uso de expertos | Gufo 0.37.0 y Qwen3.8-Flash-Next. Todavía no hay ninguno para Qwen4 |

- **Algunos archivos no están incluidos:** los perfiles de Expert pruning ([`experiments/pruning_search.py`](../../experiments/pruning_search.py) los genera), la dirección de empuje de Creativity (`creativity/push.npy`) y una edición predefinida que sirva para Qwen4.
- **Portugués en el código.** Los identificadores y las preguntas que se envían al modelo están en portugués. Las pestañas más nuevas se traducen en pantalla mediante un diccionario, y una frase que falte en él aparece en portugués.

## Hallazgos técnicos

Notas sobre cosas que medimos mientras creábamos esta herramienta, de un modelo en una máquina y sin revisión por pares. Cada una dice qué no se midió y dónde falla; [`findings`](../../findings/README.md) contiene el resumen.

- [Un desbordamiento de 4 KB al escribir en la memoria de la GPU a través de /proc/PID/mem](../../findings/03-vram-write-spill.md): en amdgpu, una escritura no alineada puede cambiar otro tensor.
- [Comprobación de una edición de pesos elegida por el propio modelo](../../findings/04-self-edit-controls.md): una dirección aleatoria resultó ser un control débil.
- [Barajar filas de una matriz](../../findings/05-sideways-step.md): las respuestas se mueven en ambos sentidos antes de que el modelo empeore.
- [Leer y escribir una respuesta de sí o no a distintas profundidades](../../findings/08-depth-read-write.md): una sola dirección añadida convierte "No" en "Yes" (sí) en 11 de 11 pares no vistos.
- [Rotar neuronas elegidas frente a editar una dirección](../../findings/02-neuron-rotation.md): elegir las neuronas importa; frente a la dirección, el resultado no es concluyente.
- [Con qué acierto el indexador de la atención dispersa ordena la atención densa](../../findings/01-indexer-lens.md): los bloques que elige concentran 0.583 de la masa de atención en su propia capa.
- [Direcciones de emoción durante la propia respuesta del modelo](../../findings/12-own-reply-route.md): la capa donde entra el empujón decide lo estable que es la frase.
- [Leer emociones antes de la respuesta](../../findings/11-reading-emotions.md): acierta lo que siente quien escribe en el 52% de 100 relatos nuevos, entre 22 nombres.
- [Qué palabras pertenecen a un tema](../../findings/10-theme-threshold.md): un solo umbral para todos los temas acierta el 96% de las veces.
- [Un empujón de curiosidad y un freno de saciedad](../../findings/07-curiosity-satiety.md): resultado negativo en 40 acertijos de jarras de agua.

## Proyectos relacionados

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): ve los pesos de un modelo como formas.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): los métodos de edición en una pequeña biblioteca de numpy.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): mira dentro de cada experto de un modelo GGUF sin cargarlo.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): lee todo lo que un archivo GGUF dice sobre un modelo y compara dos archivos.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): el Debugger como proyecto aparte, con un motor simulado para probarlo sin GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): la pestaña Partial load como proyecto aparte, con un motor simulado para probarla sin GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): pon a prueba tus pruebas dañando el modelo a propósito.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): qué cambió entre dos archivos GGUF, tensor por tensor.
- [finetune-diff](https://github.com/Aero-by-AI/finetune-diff): qué cambió un ajuste fino, sin descargarlo. Es también la pestaña Fine-tune changes.
- [weights-mcp](https://github.com/Aero-by-AI/weights-mcp): permite que la IA que ya usas lea, compare y revise archivos GGUF, y lea el modelo en marcha en este panel. También puede editar ese modelo, si lo activas.
- [demiurge](https://github.com/Aero-by-AI/demiurge): un motor que ejecuta Qwen4 desde el disco, muestra qué partes eligieron una palabra y las quita para comprobarlo.
- [pulse-core](https://github.com/Aero-by-AI/pulse-core): un lenguaje pequeño para escribir circuitos que entran en un modelo y vuelven a salir. Se ejecutan en Demiurge.
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): Qwen4-35B-A3B desmontado: cada tensor, sus ecuaciones y cómo se comprobó cada afirmación.
- [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi): la búsqueda de la automejora recursiva que hay detrás de estas herramientas, con los números y los errores.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): aprende cómo funciona un modelo por dentro, con páginas 3D interactivas.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): qué expertos de una capa corresponden a los expertos de otra, solo con el archivo del modelo.
- [trail-map](https://github.com/Aero-by-AI/trail-map): cuánto tiempo tiende a recordar cada cabeza SSM de un modelo, solo con el archivo del modelo.
- [part-cards](https://github.com/Aero-by-AI/part-cards): qué lee, escribe y calcula cada tipo de tensor, con la línea de código del motor que lo muestra.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): lee y edita los pesos de un modelo de lenguaje mientras funciona.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): deja que el modelo trabaje sobre sus propios pesos dentro de una caja cerrada, y lo deshace todo al final.

## Comunidad

Las preguntas, los resultados y las ideas son bienvenidos en el [Discord de Live weights](https://discord.gg/Xqzf6Md7jb).

## Apoya este proyecto

Ayúdame a mejorar mi laboratorio, mis experimentos y estas herramientas. Cada donación se destina a equipos, RAM y la factura de la luz.

[![Donar con PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), solo por la red Bitcoin:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Envía más de 0.000005 BTC: es posible que las cantidades menores no se acrediten.

**USDT, solo por BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Envía más de 0.01 USDT: es posible que las cantidades menores no se acrediten.

**USDT, solo por Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Envía más de 0.01 USDT: es posible que las cantidades menores no se acrediten.

## Licencia

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). Los parches para Gufo son MIT: consulta [NOTICE](../../NOTICE).

## Por qué existe esto

Que empiece la era de la exploración, interactiva y en tiempo real. Los pesos se ejecutan en tu máquina: puedes abrirlos, leerlos y cambiarlos. Defiende siempre el derecho a estudiar, construir, editar, modificar y poseer tu hardware y tu software. Esto se construyó con conocimiento que pertenece a la humanidad. No dejes que se convierta en un producto cerrado en manos de unos pocos.
