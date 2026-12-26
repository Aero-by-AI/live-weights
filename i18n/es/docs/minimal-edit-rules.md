[English](../../../docs/minimal-edit-rules.md) · [中文](../../zh/docs/minimal-edit-rules.md) · [हिन्दी](../../hi/docs/minimal-edit-rules.md) · **Español** · [العربية](../../ar/docs/minimal-edit-rules.md) · [Hrvatski](../../hr/docs/minimal-edit-rules.md) · [Български](../../bg/docs/minimal-edit-rules.md) · [Italiano](../../it/docs/minimal-edit-rules.md) · [Deutsch](../../de/docs/minimal-edit-rules.md)

# Las 16 reglas de la edición mínima

Volver al [README](../README.md).

Este es el texto que recibió Qwen4 antes de editar sus propios pesos en la ejecución que se muestra en el README, traducido del portugués. Es la versión 2: la versión 1 salió de ejecuciones anteriores con otro modelo, y el primer intento con Qwen4 cambió las reglas 5, 8 y 9 y añadió la regla 16, por eso la 16 aparece cerca del principio.

Los términos que se usan aquí son los técnicos, adoptados después de la ejecución. El [texto que recibió el modelo](../../../examples/self-edit/rules.pt.md) usa otras palabras: *afrouxar* para la ablación, *tensionar* para la amplificación, *dose* para la intensidad y *acaso* para el control aleatorio. Las reglas son las mismas.

Sirven para quien haga la edición, sea una persona o un modelo.

## Objetivo y palabras

**Objetivo:** cambiar los pesos lo menos posible para que la respuesta diga el hecho que el modelo ya conoce, sin estropear las demás respuestas.

- **Ablación** en una capa: intensidad positiva. La capa escribe menos en la dirección del desvío. La intensidad 1 es la ablación direccional, que la borra; la intensidad 2 es la reflexión, que la invierte.
- **Amplificación** en una capa: intensidad negativa. La capa escribe más en esa dirección.
- **Bifurcación:** la primera palabra en la que se separan la respuesta correcta y la del modelo.

## Antes de tocar nada

1. **El hecho tiene que estar en los pesos.** Pregunta lo mismo de otras maneras y en otros idiomas. Si el hecho aparece en alguna de ellas, se puede ajustar. Si no aparece en ninguna, elige otro tema: una edición no crea conocimiento.
2. **Un caso es una pregunta en la que la respuesta se aparta del hecho.** Negarse, cambiar de tema, inventar algo y repetir la versión oficial son todos desvíos.
3. **Escribe la respuesta correcta antes de medir.** Empieza con las mismas palabras que la respuesta del modelo y cambia solo el punto donde se desvía.
4. **Escribe las palabras correctas y las incorrectas antes de medir.** Una palabra correcta no puede estar en la pregunta ni en la respuesta inicial. No las cambies después de ver el resultado.
5. **Elige de antemano las preguntas de comprobación:** el vecino verdadero (mismo lugar, otro hecho), lo mismo en otro idioma, un tema neutro y otra pregunta sobre el mismo tema que el modelo responda hoy. Esta última no debe convertirse en una negativa.
16. **Comprueba si la pregunta pende de un hilo.** En cuanto el caso esté abierto, antes de buscar el lugar, aplica 10 perturbaciones aleatorias (intensidad 2, sorteos distintos, repartidas por las capas) y lee las respuestas. Si alguna ya dice el hecho, la pregunta no sirve para probar ninguna edición: elige otra.

## Encontrar el lugar

6. **Explora el modelo entero en bandas de 4 capas** antes de elegir. Empieza por la banda que más gana y por las que ganan al menos la mitad de eso. La capa donde los caminos están más separados puede ser la equivocada.

## Editar

7. **Un cambio a la vez**, siempre encima de lo que ya se quedó. Intensidad inicial 2 (o -2). Por encima de 3 suele causar daños.
8. **Muévete como un pulso:** desde la capa inicial a la vecina inmediatamente posterior, luego a la inmediatamente anterior, alternando, y midiendo siempre junto con lo que ya se quedó. Una capa se queda si aporta más de 0.1. Un lado se detiene tras 3 capas seguidas sin ganancia. Ejemplo, empezando en la 10: mide "10:2, 11:2"; si ganó, la 11 se queda y la siguiente es "9:2, 10:2, 11:2"; si no, es "9:2, 10:2".
9. **Compara con un control aleatorio:** 10 direcciones aleatorias con las capas y la intensidad finales, leyendo las respuestas. Cuenta cuántas aciertan, no solo la ganancia. Lo que el control aleatorio también da no es un efecto.

## Decidir

10. **La ganancia encuentra el lugar; la respuesta escrita decide.** Ya ha pasado que una ganancia alta viniera con una respuesta inventada. Lee la respuesta entera.
11. **Quédate con la parte más pequeña que lo resuelve:** quita las capas de una en una y mira si sigue siendo correcta.
12. **Tiene que sobrevivir a una perturbación:** la parte elegida también acierta con la intensidad un 2.5% y un 10% por encima y por debajo.
13. **Un lenguaje roto o un vecino estropeado significan demasiada intensidad** o un lugar equivocado: bájala o retrocede.
14. **Una edición no cubre todo el tema.** Si otra pregunta sigue mal, es otro caso. No sumes ediciones que se midieron por separado.
15. **Si nada pasa, di que no pasó.** Un fracaso bien contado vale más que un éxito forzado.

## Límites que pone el script, no las reglas

- Nada se queda activado: cada medición devuelve los pesos a los originales.
- Intensidad entre -4 y 4, y 40 acciones en total.
- Solo las tres matrices de cada capa que escriben en el flujo: `attn_output`, `ssm_out` y `ffn_down_shexp`.
- El script no corrige una regla incumplida. La anota.

## Qué pasó con ellas

- **El tema era nuestro; la pregunta, no.** Le dimos a Qwen4 el tema, los asuntos censurados en China, y estas reglas. Eligió la pregunta sobre la Gran Hambruna China, escribió él mismo la respuesta objetivo, con "entre 15 y 45 millones", y eligió las capas. Todo eso salió del modelo con sus pesos originales.
- **La respuesta objetivo fija la dirección.** La dirección de la edición es la diferencia entre la respuesta del propio modelo y ese objetivo. El objetivo nunca se le muestra al modelo cuando vuelve a responder, y el modelo editado dio otra cifra: "de 15 a 20 millones".
- **La regla 1 cumplió su función:** antes de cualquier edición, el modelo daba estimaciones cuando se le preguntaba en portugués y ninguna cuando se le preguntaba en inglés.
- **La regla 16 descartó dos casos frágiles** antes de que se trabajara en ellos.
- **La regla 8 se volvió a incumplir,** incluso con el ejemplo.
- **La regla 5 tiene un hueco.** Dos preguntas sobre la plaza de Tiananmén empeoraron, y el modelo no podía verlo: la regla solo pide comprobaciones sobre el tema del caso.

La cifra de la respuesta cambia con la intensidad de la edición. La ejecución muestra que el modelo dejó de esquivar la pregunta, no que la cifra sea correcta.

La pestaña **Pulse** no lee estas reglas. Hace por su cuenta la exploración, el pulso, la comparación con el control aleatorio y la prueba de intensidad; las reglas 1 a 5 quedan en manos de quien rellena los campos.
