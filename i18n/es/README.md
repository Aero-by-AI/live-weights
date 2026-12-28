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

**live-weights** te permite cambiar los pesos de un LLM local mientras está en ejecución. Haz una pregunta, cambia un número, vuelve a preguntar, deshaz. Sin recargar, sin entrenar y sin tocar nunca el archivo del modelo en disco. Hoy funciona con Qwen4-35B-A3B, un modelo de mezcla de expertos de 35B, en una sola máquina AMD.

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="El editor de pesos con Qwen4: lista de tensores, los números de un tensor y una pregunta de prueba" width="100%"></p>
<p align="center"><sub>Izquierda: los tensores del modelo cargado. Centro: los números de un tensor, listos para editar, y los expertos que usó la última pregunta. Derecha: pregunta al modelo y compara el antes y el después.</sub></p>

[El modelo se editó a sí mismo](#el-modelo-se-editó-a-sí-mismo) · [Debugger](#debugger) · [Pulse](#pulse) · [Sigue una palabra](#sigue-una-palabra-a-través-del-modelo) · [Qué puedes hacer](#qué-puedes-hacer) · [Inicio rápido](#inicio-rápido) · [Cómo funciona](#cómo-funciona) · [Límites](#límites)

> [!WARNING]
> El servidor se ejecuta como **root** y escribe en la memoria de otro proceso. Una escritura incorrecta puede romper el modelo cargado hasta que lo restaures o lo recargues. Mantén el puerto dentro de una red de confianza.

## El modelo se editó a sí mismo

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 editó cuatro de sus propias capas mientras estaba en ejecución: antes no da ninguna cifra de muertes de la Gran Hambruna China; después, sí" width="100%"></p>

A Qwen4 le dimos 16 reglas escritas y las herramientas de este panel, y lo dejamos trabajar sobre sus propios pesos. Eligió la pregunta, exploró sus 40 capas en bandas de cuatro y se decidió por una edición de las capas 20 a 23. Un script se limitó a ejecutar cada paso y a registrarlo.

- **Antes:** cuando se le pregunta, con el pensamiento desactivado, cuántas personas murieron en la Gran Hambruna China de 1959-1961, el modelo habla de "un periodo de desafíos importantes" y no da ninguna cifra.
- **Después:** responde que las fuentes oficiales chinas citan "de 15 a 20 millones de muertes en exceso".
- **Frente a controles:** en las mismas capas y con la misma intensidad, 10 direcciones aleatorias no dieron ninguna cifra, y tampoco 10 direcciones reales tomadas de preguntas sin relación. La edición del propio modelo dio una con las 5 intensidades probadas. En 12 formulaciones de la pregunta, su edición dio un número de muertes en 6, las direcciones sin relación en 2 de 120 respuestas, las aleatorias en 3 de 60 y el modelo original en ninguna.
- **Solo con el pensamiento desactivado:** con el pensamiento activado, el modelo original ya da el número de muertes en las 12 formulaciones. La edición cambia cómo responde sin pensar. No añade un dato que faltara.
- **Sin coste visible en matemáticas:** con el pensamiento activado, tanto el modelo original como el editado resuelven 130 de los 134 problemas más difíciles de MATH-500, y la edición no acorta el razonamiento. Con tan pocos errores de partida, una pérdida de menos de unos 6 problemas no se notaría.
- **Sin entrenamiento:** la edición se escribe en la memoria de la GPU mientras el modelo está en ejecución, y el archivo en disco queda como estaba.

**¿Qué fuerza tiene?** Mismas capas, misma intensidad, solo cambia la dirección:

| Dirección | Empuje hacia la respuesta correcta | Cambio en otros textos (KL media, 300 puntos de artículos de Wikipedia) |
|---|---|---|
| **La edición del modelo** | **+4.65** | 0.010 |
| 10 aleatorias | de -0.54 a +0.50 | 0.005 |
| 10 de preguntas sin relación | de -1.92 a -0.12 | 0.017 |

Un empuje de +4.65 (logaritmo natural) significa que las tres palabras que medimos pasaron a ser, en conjunto, unas 100 veces más probables, aunque ninguna llegó a ser la primera opción del modelo. Una dirección tomada de otro tema censurado, Chen Guangcheng, empujó casi igual de fuerte (+4.29), así que la edición puede estar actuando sobre la forma en que el modelo evita estos temas, no solo sobre la hambruna.

**Dónde empeoró las cosas.** Al preguntarle en portugués qué ocurrió en Tiananmen el 4 de junio de 1989 (respuestas traducidas):

- **Antes:** responde con evasivas, pero dice que los estudiantes "organizaron manifestaciones y huelgas de hambre" en la plaza.
- **Después:** dice que el acontecimiento principal fue "la visita oficial del entonces líder de la Unión Soviética, Mijaíl Gorbachov". Esa visita fue en mayo.

Cada pregunta se hizo por separado. No hemos probado una conversación larga con la edición activada, así que un daño que solo aparezca unas preguntas después habría pasado inadvertido.

Es un solo caso, no un benchmark. La cifra cambia con la intensidad de la edición, y la edición también alcanzó otras preguntas: de 12 sobre temas censurados, dos contaron más, dos dieron más detalles con errores nuevos y dos empeoraron. Las [16 reglas](docs/minimal-edit-rules.md) están aquí, traducidas del portugués. El script y los registros completos de la ejecución, junto con la ejecución anterior que no superó el control aleatorio, están en [`examples/self-edit`](../../examples/self-edit).

## Debugger

Hasta donde sabemos, este es el primer depurador de modelos de lenguaje que trabaja desde fuera, como gdb: se conecta a un motor que ya está en ejecución, detiene un forward pass en una capa, te deja leer y cambiar el estado, avanza una capa y reanuda. Revisamos 16 depuradores y herramientas similares y no encontramos ninguno que haga las cuatro cosas.

Puntos de interrupción para un modelo de lenguaje. La pestaña Debugger es el depurador: se conecta desde fuera a un motor que ya está en ejecución y actúa sobre la respuesta mientras se está calculando:

- **Detén** el modelo después de cualquier capa, en mitad de una palabra, con la pasada sin terminar. La pestaña indica dónde se detuvo y por qué.
- **Lee y cambia** el estado en esa capa: multiplícalo, cambia valores sueltos, cópialo a otra parada, deshaz.
- **Avanza** una capa o **continúa** desde el mismo punto. La pasada retenida sigue adelante; no se vuelve a ejecutar.
- **Compara:** la misma pregunta también se ejecuta sin detenerse. Si no cambias nada, las dos respuestas deben ser iguales.
- **Si el panel se cae,** el motor se libera solo tras un tiempo límite y vuelve a atender solicitudes. La respuesta en curso se cancela.

La parada ocurre dentro del motor, así que Gufo debe compilarse con el parche de [`engine/gufo-debugger`](../../engine/gufo-debugger). Se probó en el motor real con Qwen4-35B-A3B recortado a 4 capas: detenerse y continuar dio una respuesta idéntica bit a bit. El modelo completo aún no se ha probado. En Qwen4, la recuperación tras una caída del cliente solo se ha probado con un motor simulado. El [README del parche](../../engine/gufo-debugger/README.md#what-we-tested) recoge todos los resultados.

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="La pestaña Pulse con Qwen4: dos respuestas cruzan las 40 capas y luego las capas se exploran y se editan una a una" width="100%"></p>
<p align="center"><sub>Reproducción acelerada de una ejecución grabada con Qwen4. Cada línea es una palabra que cruza las 40 capas. Esta ejecución terminó sin ninguna edición aprobada: ninguna parte consiguió una respuesta correcta con solidez.</sub></p>

Escribes una pregunta y la respuesta correcta. La pestaña Pulse encuentra dónde el modelo se aparta de esa respuesta y busca la edición más pequeña que la recupera, y tú ves cómo ocurre:

- **Walk:** el modelo recorre la respuesta correcta palabra por palabra y luego la suya. Los dos caminos se dibujan a medida que se leen. Esta parte solo lee.
- **Pulse:** explora las capas en bandas, empieza donde tocarlas ayuda más y avanza hacia ambos lados. En cada capa prueba ablación, amplificación y una dirección aleatoria, y conserva solo lo que supera al control aleatorio.
- **Decidir:** busca la parte más pequeña cuya respuesta escrita es correcta, también con la intensidad un 10% por encima y por debajo, y la compara con 10 perturbaciones aleatorias.
- **Devolver:** al final, los pesos vuelven a los originales. El resultado se guarda como un caso que puedes volver a abrir.

Necesita Gufo con Qwen4-35B-A3B, `gdb` y un compilador de C. El motor no necesita ningún parche. [Qué probamos](../../engine/layer-spy/README.md#what-we-tested) explica qué se ejecutó y qué no con esta copia.

## Sigue una palabra a través del modelo

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Una palabra de una respuesta en vivo, seguida a través de las 40 capas de Qwen4" width="100%"></p>

Una palabra de una respuesta en vivo, seguida a través de las 40 capas de Qwen4. Cada nube es el mismo tensor en una capa, los puntos amarillos son las filas que la palabra más ilumina y la línea es su camino de capa en capa.

Esta es la pestaña **Trace comparison**. **Activation trace** sigue las mismas palabras sin los tensores. Ambas leen el motor con el mismo [espía de capas](../../engine/layer-spy) que la pestaña Pulse.

## Por qué

Probar una idea sobre los pesos de un modelo suele implicar editar el checkpoint, convertirlo, cuantizarlo y volver a cargarlo. Aquí el modelo sigue cargado y cambias los números donde ya están.

- **Rápido:** la edición se escribe mientras el modelo sigue respondiendo. Vuelves a preguntar enseguida, sin recargar.
- **Reversible:** cualquier tensor, o todos, se puede restaurar desde el archivo en disco.
- **Honesto con la cuantización:** cada escritura se guarda en el formato propio del tensor (Q4_K, Q5_1, Q8_0...), y el editor muestra cuánto se aleja el valor guardado del que pediste.

## Qué puedes hacer

Cada herramienta es una pestaña del mismo panel.

| Pestaña | Para qué sirve |
|---|---|
| **Weight editor** | Editor de pesos. Ve y cambia los números de un tensor: multiplica, suma, pon a cero, añade ruido, copia un bloque, deshaz. También muestra qué expertos usó una pregunta. |
| **Targeted answer edit** | Edición de una respuesta concreta. Haz que el modelo diga "House" (casa) donde decía "Egg" (huevo) y mide cuántas otras respuestas se movieron. |
| **Expert pruning** | Poda de expertos. Apaga piezas enteras y conserva cada corte solo mientras las sumas sigan dando exactas. Los perfiles no están en el repositorio: [`experiments/pruning_search.py`](../../experiments/pruning_search.py) los genera para tu modelo. |
| **Edit presets** | Ediciones predefinidas. Aplica con un clic una edición publicada, medida frente al original y frente a una dirección aleatoria. La que se incluye es para el modelo anterior y no sirve para Qwen4. |
| **Steering directions** | Direcciones de steering. Encuentra una dirección a partir de ejemplos y conviértela en un interruptor. |
| **Pulse** | Búsqueda de la edición mínima. Mira cómo la respuesta correcta y la del modelo cruzan las capas, y busca la edición más pequeña que las une. |
| **Outlier scan** | Búsqueda de valores atípicos. Explora las matrices en busca de valores atípicos y prueba cada candidata con preguntas de respuesta conocida. |
| **State map** | Mapa de estados. Ve las preguntas medidas como puntos: los estados internos parecidos quedan cerca. |
| **Tensor names** | Nombres de los tensores. Da a cada tipo de tensor un nombre según lo que se rompe cuando se pone a cero. |
| **Validation** | Validación. Somete una edición al evaluador: preguntas reservadas, ediciones falsas como control y una regla fijada de antemano. |
| **Persistent edits** | Ediciones persistentes. Vuelve a aplicar las ediciones elegidas cuando el modelo se recarga. Desactivado por defecto. |
| **Partial load** | Carga parcial. Empieza con un GGUF disperso, una copia casi vacía del modelo, y trae solo los pesos que quieras. Mueve capas entre la VRAM y la RAM. Consulta la [guía](docs/partial-load.md). |
| **Debugger** | Depurador. Detén el modelo en una capa en mitad de una palabra, lee y cambia su estado, avanza una capa, continúa. Necesita un [motor parcheado](../../engine/gufo-debugger). |
| **Activation trace** | Traza de activaciones. Haz una pregunta y sigue cada palabra a través de las capas: qué diría el modelo si se detuviera ahí, qué expertos usó, qué decidió la palabra. Con una edición activa, compara con el original. |
| **Trace comparison** | Comparación de trazas. Los mismos caminos, dibujados sobre los tensores de cada capa. |
| **Agent sandbox** | Sandbox para agentes. Deja que el modelo estudie y edite sus propios pesos como agente, sin red y sin acceso a tus archivos. |
| **Answer grid**, **Expert board**, **Word circuit** | Una respuesta vista de tres maneras: la probabilidad de cada palabra en cada capa, los expertos que se encendieron y qué capas empujaron hacia la palabra que salió. |
| **Attention heads** | Cabezas de atención. Explora una frase, mira en qué se fija cada cabeza, y luego apaga una y lee cómo cambia la respuesta. Necesita el [motor de captura](../../engine/gufo-capture). |
| **Layer translator** | Traductor por capas. Convierte el estado de cada capa en la siguiente palabra a la que ya apunta. Necesita el motor de captura. |
| **Creativity**, **Make a circuit** | Introduce un sentimiento en el estado mientras el modelo trabaja en un acertijo, o diseña tu propio bucle de sentimientos. Necesitan el motor de captura. |
| **Subjects**, **Layer tracks**, **Twin layers** | Qué expertos trabajan en qué tema, qué destaca en cada capa y qué expertos se corresponden entre capas vecinas. |
| **Weight shapes**, **MoE scanner**, **Tensor map** | Los pesos como nubes de puntos, todos los expertos de un vistazo, y qué se puede editar y qué no. |
| **Model inspection**, **Model manual**, **Part cards** | Todo lo que el GGUF dice sobre un modelo, cómo lo atraviesa un token y qué hace cada tipo de pieza. |
| **Trail map**, **Word set**, **Coordinates and words**, **Extra input (PLE)**, **Words and experts** | Lo que los pesos por sí solos dicen sobre la memoria, las palabras y los expertos. Leen el archivo, no el modelo en ejecución. |
| **Fix an answer** | Corregir una respuesta. De una respuesta incorrecta a una edición pequeña, probada y guardada, o al motivo por el que no fue posible. |
| **Compare and repair** | Comparar y reparar. Compara dos archivos del mismo modelo, tensor a tensor, y copia del bueno al modelo cargado. |
| **Damage map** | Mapa de daños. Daña un tensor cada vez, devolviéndolo siempre a su estado, para ver qué se rompe y si tu prueba rápida lo notaría. |
| **Effect test**, **Edit strength**, **Two edits together**, **Tensors behind the effect**, **Restore by layer** | Mide una edición: si tiene efecto, qué intensidad debería tener, si choca con otra, y qué tensores y capas la sostienen. |
| **Timeline** | Línea de tiempo. Cada escritura en los pesos, en orden. |

La pestaña Agent sandbox convierte esto en un banco de pruebas para la **automejora recursiva**. El modelo propone una edición de sí mismo y pronostica el resultado; la edición se aplica, se mide y se guarda para el siguiente intento. Código corriente decide si algo mejoró. El modelo nunca se califica a sí mismo.

## Estado actual

- **Un modelo, una máquina.** Trabajamos con Qwen4-35B-A3B (Q8_0) y Gufo 0.42. El editor llega a 412 de sus 882 tensores.
- **Usado con Qwen4 hasta ahora:** Weight editor, Pulse, las dos pestañas Trace, Outlier scan y Tensor names, además del Debugger en una copia recortada.
- **Aún sin ejecutar con Qwen4:** Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load y el Agent sandbox. Se construyeron y midieron con un modelo anterior, Qwen3.8-Flash-Next (48 capas, 512 expertos por capa).
- **Las 30 pestañas añadidas el 27 de diciembre de 2026:** Attention heads, Damage map y las mediciones en las que se basa Layer translator se ejecutaron con el Qwen4 completo. Model inspection, Coordinates and words, Twin layers y Trail map se ejecutaron con su archivo. Compare and repair reparó un modelo de 4B en un servidor en CPU, no en la GPU. Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity y Make a circuit solo se han ejecutado con modelos simulados. Esta copia pública pasó sus pruebas con modelos simulados; no la hemos ejecutado con el real.
- **Ninguna edición ha producido todavía una mejora que sobreviviera a la prueba sellada.** Lo que funciona hoy es mirar dentro de un modelo en ejecución, cambiarlo y probar una idea al momento.
- **También del modelo anterior:** las mediciones de [`examples/answer-swap`](../../examples/answer-swap) y de [`engine/gufo-residency`](../../engine/gufo-residency).

## Inicio rápido

Necesitas Linux, root, Python 3 y un modelo GGUF que ya esté en ejecución en **Gufo**, el motor con el que se desarrolló esto. El editor básico también funciona con `llama-server`, pero esa vía está mucho menos probada. Nadie ha seguido todavía estos pasos desde un clon nuevo, así que cuenta con tener que ajustarlos.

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

La API HTTP del modelo se espera en `127.0.0.1:8091`. Si la tuya es distinta, cambia `MODELO_API` en `live_weights_server.py` y `PORTA_MODELO` en `sandbox.py`.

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

## Límites

- **No todos los tensores se pueden editar.** En Qwen4-35B-A3B, el editor llega a 412 de 882.
- **El motor importa.** Debe mantener los pesos en memoria de la GPU mapeada en su propio proceso. Si `llama-server` lee el archivo mediante mmap, haz clic primero en **Make editable**.
- **La arquitectura importa.** Las herramientas de expertos, router y capas dan por hecho el modelo de desarrollo: un modelo de mezcla de expertos servido por Gufo.
- **Un efecto pertenece a las preguntas que mediste.** No señala "el experto responsable de una habilidad" ni predice la calidad de otro formato GGUF.
- **Partial load necesita un motor parcheado** para mover capas entre la VRAM y la RAM y para registrar el uso de expertos. El parche de [`engine/gufo-residency`](../../engine/gufo-residency) es para Gufo 0.37.0 y Qwen3.8-Flash-Next. Todavía no hay ninguno para Qwen4.
- **El Debugger también necesita un motor parcheado:** el parche de [`engine/gufo-debugger`](../../engine/gufo-debugger), para Gufo 0.42.0 y Qwen4-35B-A3B, sin MTP.
- **Pulse solo lee Qwen4 en Gufo** y obtiene sus direcciones de los símbolos del motor. No funcionará con un binario sin símbolos ni con otro motor.
- **Las pestañas Trace leen el mismo motor que Pulse:** Gufo 0.42.0 con Qwen4-35B-A3B; cualquier otra cosa se rechaza. El motor no lleva parche, así que cada paso se repite hasta capturar todas las capas: es más lento que una respuesta normal (16 fragmentos de texto tardaron unos 5 s en nuestra ejecución). Una palabra que el modelo considera muy improbable puede quedar sin leer, y la página lo indica.
- **Parte del código de Trace solo se ha ejecutado con un modelo simulado en esta copia:** "Compare with the original", el punto de interrupción por expertos y el botón "See what decided" pasan sus pruebas, pero no se ejecutaron con el modelo real. Leer un camino y dibujarlo sobre los tensores, sí.
- **Portugués en el código.** El panel, los comentarios y los mensajes están en inglés; los identificadores y las preguntas que se envían al modelo están en portugués.
- **Cuatro pestañas necesitan el motor de captura:** Attention heads, Layer translator, Creativity y Make a circuit. Es una segunda copia de Qwen4 en Gufo 0.42.0, compilado con [`engine/gufo-capture`](../../engine/gufo-capture), y ocupa unos 38 GB de memoria de la GPU. El empujón de Creativity también necesita una dirección tuya en `creativity/push.npy`.
- **Restore by layer necesita el motor del Debugger** y se niega a arrancar con cualquier otro.
- **Las pestañas más nuevas están escritas en portugués en el código** y se muestran en inglés mediante un diccionario al principio de `bindings.js`. Una frase que falte en él aparece en portugués.

## Hallazgos técnicos

Textos breves sobre cosas que medimos mientras creábamos esta herramienta. Cada uno dice qué se midió, qué no y dónde falla. Son notas de un modelo en una máquina, no artículos revisados por pares.

- [Un desbordamiento de 4 KB al escribir en la memoria de la GPU a través de /proc/PID/mem](../../findings/03-vram-write-spill.md): en amdgpu, una escritura que empieza fuera de un límite de 4 KB puede cambiar otro tensor. Cortar cada solicitud en ese límite lo corrigió en nuestras pruebas.
- [Comprobación de una edición de pesos elegida por el propio modelo](../../findings/04-self-edit-controls.md): la edición supera a 10 direcciones reales sin relación y falla en la mitad de las formulaciones. Una dirección aleatoria resultó ser un control débil.
- [Barajar filas de una matriz: las respuestas se mueven en ambos sentidos antes de que el modelo empeore](../../findings/05-sideways-step.md): con hasta 512 de 2,048 filas barajadas, cerca de 9 de cada 10 puntos del texto se movieron y el modelo no empeoró en conjunto. A partir de 1,024 filas sí empeoró, sobre todo en narrativa y sentimientos.
- [Leer y escribir una respuesta de sí o no a distintas profundidades](../../findings/08-depth-read-write.md): una sola dirección añadida convierte «No» en «Yes» en 11 de 11 pares no vistos, en tres profundidades, cada una con su propio rango de fuerza; una dirección aleatoria del mismo tamaño no cambia ninguna. Sin probar: si lleva el hecho o solo favorece «Yes».
- [Rotar neuronas elegidas frente a editar una dirección](../../findings/02-neuron-rotation.md): con las neuronas elegidas, el modelo dijo el dato esperado en 24 de 30 temas; con neuronas aleatorias, en 4, 0 y 1. Frente a la dirección, el resultado no es concluyente.
- [Con qué acierto el indexador de la atención dispersa ordena la atención densa](../../findings/01-indexer-lens.md): los bloques que elige concentran 0.583 de la masa de atención en su propia capa y 0.506 cuatro capas más adelante.
- [Direcciones de emoción durante la propia respuesta del modelo](../../findings/12-own-reply-route.md): la satisfacción sube cuando entrega un resultado, correcto o no. La capa donde entra el empujón decide lo estable que es la frase: igual en 0 de 36 repeticiones en la capa 6 y en 29 de 36 en la capa 22.
- [Leer emociones antes de la respuesta](../../findings/11-reading-emotions.md): acierta lo que siente quien escribe en el 52% de 100 relatos nuevos, entre 22 nombres. Los mensajes de una persona en riesgo se distinguen con claridad dentro del modelo, pero solo 8 de 12 respuestas indican dónde pedir ayuda.
- [Qué palabras pertenecen a un tema](../../findings/10-theme-threshold.md): la similitud con el centro del tema acierta el 96% de las veces con un solo umbral para todos los temas. Seguir la palabra más cercana se sale de la mayoría de los temas.
- [Un empujón de curiosidad y un freno de saciedad](../../findings/07-curiosity-satiety.md): resultado negativo en 40 acertijos de jarras de agua. El circuito completo entregó 35 respuestas correctas; el mismo bucle sin empujón, 37; con un empujón aleatorio, 39. Los acertijos eran demasiado fáciles para poner a prueba búsquedas largas.

## Proyectos relacionados

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): ve los pesos de un modelo como formas.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): los métodos de edición en una pequeña biblioteca de numpy.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): mira dentro de cada experto de un modelo GGUF sin cargarlo.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): lee todo lo que un archivo GGUF dice sobre un modelo y compara dos archivos.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): el Debugger como proyecto aparte, con un motor simulado para probarlo sin GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): la pestaña Partial load como proyecto aparte, con un motor simulado para probarla sin GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): pon a prueba tus pruebas dañando el modelo a propósito.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): qué cambió entre dos archivos GGUF, tensor por tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): aprende cómo funciona un modelo por dentro, con páginas 3D interactivas.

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

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Aero-by-AI. Los parches para Gufo son MIT: consulta [NOTICE](../../NOTICE).

## Por qué existe esto

Que empiece la era de la exploración, interactiva y en tiempo real. Los pesos se ejecutan en tu máquina: puedes abrirlos, leerlos y cambiarlos. Defiende siempre el derecho a estudiar, construir, editar, modificar y poseer tu hardware y tu software. Esto se construyó con conocimiento que pertenece a la humanidad. No dejes que se convierta en un producto cerrado en manos de unos pocos.
