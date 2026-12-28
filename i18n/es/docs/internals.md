[English](../../../docs/internals.md) · [中文](../../zh/docs/internals.md) · [हिन्दी](../../hi/docs/internals.md) · **Español** · [العربية](../../ar/docs/internals.md) · [Hrvatski](../../hr/docs/internals.md) · [Български](../../bg/docs/internals.md) · [Italiano](../../it/docs/internals.md) · [Deutsch](../../de/docs/internals.md)

# Cómo funciona

Volver a la [documentación](README.md).

## Encontrar los pesos

1. El servidor busca un `gufo serve` o `llama-server` en ejecución que tenga mapeada memoria de la GPU o, en la CPU, el propio archivo GGUF, y lee la ruta del modelo en su línea de comandos.
2. Lee la cabecera del archivo GGUF: el nombre, el tipo, la forma y la posición de cada tensor.
3. Compara el inicio de cada bloque de memoria de la GPU en `/proc/PID/maps` con el inicio de cada tensor en el archivo. Una coincidencia solo se acepta si el principio, el medio y el final son iguales.
4. Las direcciones se guardan en `/var/tmp/pesos_vivo/PID.json` hasta que el modelo se recarga.

Un tensor sin coincidencia no se puede leer ni editar. Eso ocurre cuando el motor lo convierte al cargarlo, lo mantiene en la CPU o lo almacena junto con otros. En Qwen4-35B-A3B Q8_0 con Gufo se encuentran 648 de 882: 34.4 GB, entre ellos las matrices de expertos, de atención y de espacio de estados.

Con `llama-server`, la búsqueda también cubre los tensores empaquetados dentro de un bloque mayor y los modelos que se ejecutan desde el archivo en la CPU. En este último caso la memoria es el propio archivo, así que la edición se rechaza hasta que haces clic en **Make editable**, que lo reemplaza por una copia privada dentro del proceso.

## Cambiar un número

Los pesos se almacenan en bloques comprimidos. Para cambiar un valor, el servidor lee el bloque, lo convierte en números, aplica el cambio, lo vuelve a comprimir en el mismo formato y lo escribe a través de `/proc/PID/mem`. La siguiente palabra que calcula el modelo ya lo usa.

El valor almacenado puede diferir un poco del que pediste, porque un bloque tiene pocos bits. El editor muestra ambos. F32, F16, BF16 y Q8_0 se escriben directamente; los demás tipos necesitan `libggml-base.so`.

## Devolverlo a su estado

El original siempre es el archivo GGUF. **Restore** copia sus bytes sobre la memoria. **Undo** conserva los bytes anteriores a cada operación en la memoria del propio servidor, así que se pierde cuando el servidor se reinicia. Con Restore eso no ocurre.

## Mantener separadas las ediciones

- **Un trabajo a la vez.** Un trabajo que escribe en los pesos, o que mide con ellos, toma una reserva mientras dura. Nadie espera en cola: un segundo trabajo se rechaza.
- **Cada fila tiene un dueño.** El panel registra qué pestaña editó qué filas. Una pestaña no puede escribir sobre las filas de otra, y al desactivarla solo devuelve las suyas.
- **El puerto del modelo se cierra durante las ediciones.** La primera escritura añade una regla de `iptables` que bloquea el acceso de otros programas locales al puerto 8091. Antes, el servidor espera hasta 90 segundos a que terminen las solicitudes en curso; si no terminan, no se escribe nada. El puerto se vuelve a abrir cuando todos los pesos coinciden con el archivo. Solo pasan los procesos del propio root, y la regla cubre únicamente las conexiones locales. Solo se aplica al puerto 8091: si el motor está en otro puerto, los demás programas pueden seguir accediendo al modelo durante una edición.

## Leer el modelo mientras piensa

| Qué | Cómo | Lo usan |
|---|---|---|
| Expertos elegidos por el router | `gdb` encuentra la dirección una vez por carga; después se lee la memoria durante la solicitud | Weight editor |
| Estado al final de cada capa | [`engine/layer-spy`](../../../engine/layer-spy/README.md), con direcciones que se encuentran de la misma forma | Pulse, Activation trace, Trace comparison |
| Detener y cambiar el estado | Un [parche en el motor](../../../engine/gufo-debugger/README.md) | Debugger |

Los dos primeros pausan el motor durante un segundo, aproximadamente, una vez por carga.

## Medir una edición

- **Las mismas preguntas, antes y después,** a temperatura 0 y con una semilla fija.
- **Un control aleatorio:** el mismo cambio con una dirección aleatoria o con expertos aleatorios. Si hace lo mismo, la dirección no era la causa.
- **Preguntas reservadas** en Validation y en el Agent sandbox. No se usaron para hacer la edición y se ejecutan una sola vez.
- **Estadística:** McNemar exacto para respuestas pareadas, Holm para pruebas múltiples. Decide el código, no el modelo.

## La jaula

Una sesión de agente se ejecuta con `systemd-run` como usuario temporal, sin red, sin carpeta personal y con un sistema de solo lectura. Un socket conduce a una compuerta que reenvía solicitudes al modelo y una lista corta de operaciones del panel. La compuerta cuenta las ediciones, exige una hipótesis y un pronóstico, y lo registra todo en `/var/lib/pesos-gaiola`.

## Dónde se guarda cada cosa

| Lugar | Contenido |
|---|---|
| `/etc/pesos-vivo/pesos-dono.chave` | La clave de propietario, legible por root |
| `/var/tmp/pesos_vivo/` | Direcciones y lista de ediciones de cada carga del modelo |
| `diario.jsonl` | Registro de ediciones y mediciones |
| `edicoes/` | Ediciones guardadas en el Weight editor |
| `exports/` | Copias del modelo hechas con **Export to the GGUF**, una carpeta por copia |
| `trace/nuvens/`, `trace/cache/` | Los dibujos de los tensores y otros archivos que las pestañas Trace pueden volver a generar |
| Una carpeta por pestaña, como `answer_edit/` o `pulse/` | Lo que guardó esa pestaña |
| `/var/lib/pesos-gaiola/` | Registros de las sesiones de agente |

Todas las carpetas de esta lista que son propias del proyecto están en `.gitignore`.
