[English](../../../docs/README.md) · [中文](../../zh/docs/README.md) · [हिन्दी](../../hi/docs/README.md) · **Español** · [العربية](../../ar/docs/README.md) · [Hrvatski](../../hr/docs/README.md) · [Български](../../bg/docs/README.md) · [Italiano](../../it/docs/README.md) · [Deutsch](../../de/docs/README.md)

# Documentación

Empieza aquí si quieres usar live-weights, automatizarlo con scripts o modificarlo. Para saber qué es el proyecto, consulta el [README principal](../README.md).

| Guía | Léela para |
|---|---|
| [Primeros pasos](getting-started.md) | Instalarlo, abrir el panel, hacer una primera edición y deshacerla |
| [Las pestañas](tabs.md) | Saber qué hace cada pestaña, paso a paso, y qué deja activado |
| [Cómo funciona](internals.md) | Entender cómo se encuentra, se edita y se devuelve a su estado un modelo en ejecución |
| [API HTTP, línea de comandos y MCP](api.md) | Controlarlo desde un script o conectar un agente |
| [Solución de problemas](troubleshooting.md) | Buscar un mensaje de error |
| [Modificar el código](development.md) | Añadir una pestaña, ejecutar las pruebas |
| [Qué hace cada archivo](files.md) | Orientarte en el repositorio |

Sobre una herramienta concreta:

- [Carga parcial](partial-load.md)
- [Las 16 reglas de la edición mínima](minimal-edit-rules.md)
- [Puntos de interrupción por capa para Gufo](../../../engine/gufo-debugger/README.md) y [su protocolo](../../../engine/gufo-debugger/PROTOCOL.md)
- [Captura de la atención, apagado de cabezas y empuje del estado para Gufo](../../../engine/gufo-capture/README.md)
- [Mover capas y registrar el uso de expertos](../../../engine/gufo-residency/README.md)
- [Espía de capas](../../../engine/layer-spy/README.md)
- [Ejemplo: intercambiar una respuesta](../../../examples/answer-swap/README.md)
- [Ejemplo: el modelo elige una edición de sus propios pesos](../../../examples/self-edit/README.md)

## Palabras que se usan aquí

| Palabra | Significado |
|---|---|
| Tensor | Un bloque de pesos con nombre, como `blk.20.ffn_down_shexp.weight`. `blk.20` es la capa 20 |
| Fila, columna, bloque | Posición dentro de un tensor. En los tensores de expertos, cada bloque es un experto |
| Experto | Una de las redes pequeñas de una capa en un modelo de mezcla de expertos. Un router elige unas pocas para cada palabra |
| Dirección | Una lista de números, uno por cada dimensión del estado del modelo. Quitarla significa que la capa deja de escribir a lo largo de ella |
| Intensidad | Hasta dónde llega una edición a lo largo de una dirección. 0 es ningún cambio, 1 es ablación, 2 es reflexión |
| Ablación | Quitar una dirección de lo que escribe una capa. Con intensidad 2, en cambio, la dirección se invierte: reflexión |
| Amplificación | Lo contrario: la capa escribe más a lo largo de la dirección |
| Control aleatorio | La misma edición con una dirección aleatoria o números aleatorios. Un efecto que el control también tiene no es un efecto |
| Restaurar | Volver a copiar los bytes originales desde el archivo GGUF |
