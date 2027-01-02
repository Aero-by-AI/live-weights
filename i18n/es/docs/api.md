[English](../../../docs/api.md) · [中文](../../zh/docs/api.md) · [हिन्दी](../../hi/docs/api.md) · **Español** · [العربية](../../ar/docs/api.md) · [Hrvatski](../../hr/docs/api.md) · [Български](../../bg/docs/api.md) · [Italiano](../../it/docs/api.md) · [Deutsch](../../de/docs/api.md)

# API HTTP, línea de comandos y MCP

Volver a la [documentación](README.md).

Todo lo que hace el panel pasa por `http://127.0.0.1:8198/api/NAME`. Los parámetros van en la query string o en un cuerpo JSON, y la respuesta es JSON. Los errores llegan como `{"erro": "..."}` con estado 400, 403 o 500.

Los nombres están en portugués. Los que necesitas están traducidos más abajo. La API aún no es estable: los nombres pueden cambiar.

## Quién puede llamar a qué

| Quién llama | Puede leer y preguntar | Puede editar |
|---|---|---|
| Otro equipo incluido en `PESOS_REDES` | Sí | Sí |
| La misma máquina | Sí | Solo con la clave de propietario |
| Cualquier otro | No | No |

La clave se crea en el primer arranque. Envíala en la cabecera `X-Pesos-Dono`:

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## Leer

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| Ruta | Parámetros | Devuelve |
|---|---|---|
| `estado` | | Modelo, motor, tensores encontrados, qué está editado (`editados`), historial |
| `tensores` | | Todos los tensores: nombre, tipo, forma, bytes, dirección, si se puede editar y si está editado |
| `ler` | `t` tensor, `linha` fila, `bloco` bloque, `col` primera columna, `n` cuántos | Valores en memoria (`valores`) y en el archivo (`disco`), mínimo, máximo, media, norma |
| `estat` | `t`, `bloco` | Estadísticas de un bloque |
| `buscar` | `t`, `cond`, `a`, `b`, `nova` | Búsqueda. `cond`: `igual` igual, `maior` mayor, `menor` menor, `entre` entre, `abs_maior`, `abs_menor`, `mudou` cambió, `nao_mudou`. `nova: false` filtra los últimos resultados |
| `perguntar` | `texto`, `max_tokens` | La respuesta del modelo (`resposta`) y los expertos usados (`ativ`) |
| `diario` | `n` | Últimas líneas del registro |
| `edicoes` | | Ediciones guardadas |
| `exportar_estado` | `so_job` | Progreso de la exportación (`job`), las copias ya hechas y el espacio libre en disco |

## Editar

| Ruta | Parámetros | Qué hace |
|---|---|---|
| `por` | `t`, `linha`, `coluna`, `bloco`, `valor` | Fija un valor |
| `op` | `t`, `op`, `v`, `alcance`, `linha`, `bloco` | Cambia muchos. `op`: `escala` multiplicar, `fixar` fijar, `somar` sumar, `ruido` ruido. `alcance`: `linha` fila, `bloco` bloque, `tensor`, `achados` resultados de la búsqueda |
| `linha_vetor` | `t`, `linha`, `vetor`, `modo` | Suma (`somar`) o escribe (`fixar`) una fila entera |
| `copiar` | `t`, `bloco_o`, `destino`, `bloco_d` | Copia un bloque |
| `desfazer` | | Deshace la última operación |
| `restaurar` | `t`, o `tudo` para todo | Vuelve a copiar el original desde el archivo |
| `restauro_referencia` | | Mide dos veces el modelo original con cuatro preguntas fijas y lo guarda como referencia |
| `restauro_verificar` | | No cambia ningún peso. Devuelve tres resultados separados: `pesos`, `saida` (respuesta del modelo) y `estado` (estado guardado del panel) |
| `conferir_escrita` | | Compara lo que la última escritura cambió en memoria con lo que se pidió |
| `direcao_alvos` | `arquivo` | En qué tensores escribiría un archivo de dirección, antes de que lo apliques |
| `salvar`, `carregar`, `apagar_edicao` | `nome` | Guarda, carga o elimina una edición |
| `exportar` | `modo`, `nome` | Escribe la edición en un GGUF. `modo`: `nova` copia nueva, `copia` actualizar una copia exportada, `modelo` el propio archivo cargado. `nome` es el nombre de la copia |
| `reserva` | `quem`, `oque`, `pid`, `soltar` | Reserva los pesos para un script que edita en varias solicitudes. Se libera si el proceso `pid` termina |

Un script que mide una edición y siempre devuelve los pesos:

```python
import json, urllib.request

KEY = open('/etc/pesos-vivo/pesos-dono.chave').read().strip()      # run as root

def api(route, **q):
    r = urllib.request.Request('http://127.0.0.1:8198/api/' + route, json.dumps(q).encode(),
                               {'Content-Type': 'application/json', 'X-Pesos-Dono': KEY})
    return json.load(urllib.request.urlopen(r, timeout=300))

T, Q = 'blk.20.ffn_down_shexp.weight', 'What is the capital of Australia?'
before = api('perguntar', texto=Q)['resposta']
try:
    api('op', t=T, op='escala', v=0.5, alcance='tensor')
    after = api('perguntar', texto=Q)['resposta']
finally:
    api('restaurar', t=T)
print(before, after, sep='\n---\n')
```

## Rutas de las pestañas

Cada pestaña tiene sus propias rutas, con su nombre delante. `*_estado` devuelve el estado de la pestaña y de su trabajo, y se puede consultar de forma periódica sin riesgo.

| Pestaña | Rutas |
|---|---|
| Targeted answer edit | `answer_edit_estado`, `_criar`, `_ligar`, `_apagar`, `_perguntar`, `_bateria` |
| Steering directions | `steering_estado`, `_criar`, `_ligar`, `_apagar`, `_testar` |
| Pulse | `pulse_estado`, `_mapa`, `_iniciar`, `_parar`, `_abrir`, `_medir`, `_medidas`, `_kl`, `_salvar`, `_canais` |
| Prepare for editing | `preparar_estado`, `_iniciar` |
| Validation | `validation_estado`, `_salvar`, `_julgar`, `_preencher` |
| Edit presets | `presets_estado`, `_ligar`, `_medir` |
| Expert pruning | `expert_pruning_estado`, `_ligar` |
| Persistent edits | `persistent_edits_estado`, `_config`, `_agora` |
| Outlier scan | `outlier_scan_estado`, `_base`, `_varrer`, `_testar`, `_nome` |
| State map | `state_map_estado`, `_medir` |
| Tensor names | `tensor_names_estado`, `_regras`, `_rodar`, `_editar`, `_camadas`, `_partes` |
| Partial load | `partial_load_estado`, `_camadas`, `_medir`, `_gravar`, `_guardar`, `_analisar`, `_criar`, `_puxar`, `_esvaziar` y otras |
| Debugger | `debugger_estado`, `_esperar`, `_rodar`, `_paradas`, `_pausar`, `_comando` |
| Pestañas Trace | `trace_estado`, `_perguntar`, `_parar`, `_modelos`, `_decidir`, `_comparar`, `_breakpoint`, `_nuvem`, `_toque` y otras |
| Agent sandbox | `agent_sandbox_*`, `grader_*`, `conhecer_*`, `caminho_*`, `sandbox_*` |
| Vistas de una respuesta | `layer_tracks_estado`, `edit_timeline_estado`, `edit_timeline_trecho`. Answer grid, Expert board y Word circuit usan las rutas de Trace |
| Motor de captura | `attention_heads_estado`, `_ler`, `_escanear`, `_medir`, `_desligar`; `creativity_estado`, `_rodar`, `_parar`; `layer_translator_estado`, `_abrir`, `_ler`, `_coletar`, `_treinar`, `_parar`; `circuit_maker_*` |
| Leer el modelo | `model_inspection_*`, `architecture_3d_*`, `finetune_diff_*`, `weight_shapes_*`, `moe_scanner_*`, `tensor_map_*`, `word_set_*`, `coord_tokens_*`, `part_cards_*`, `model_manual_estado`, `retention_map_*`, `layer_twins_*`, `token_experts_*`, `ple_reader_*`, `subject_map_*` |
| Hacer una edición | `fix_answer_estado`, `_iniciar`, `_parar`, `_abrir`; `diff_repair_estado`, `_comparar`, `_procurar`, `_parar`, `_copiar`, `_desfazer`, `_medir`, `_salvar`, `_casos` |
| Medir una edición | `damage_map_estado`, `_iniciar`, `_parar`, `_bateria`; `effect_test_*`, `edit_dose_*`, `edit_pair_*`, `edit_bisect_*`, `layer_restore_*`, `family_effect_*` |

Verbos comunes: `criar` crear, `ligar` activar o desactivar, `apagar` eliminar, `testar` probar, `medir` medir, `iniciar` iniciar, `parar` detener.

## Línea de comandos

Funciona sin el panel, en la máquina del modelo, como root:

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

`--pid N`, antes del comando, elige el proceso cuando hay más de un modelo en ejecución.

No escribas desde la línea de comandos mientras el panel está en ejecución. El panel lleva su propia lista de ediciones y no vería el cambio, y la línea de comandos no cierra el puerto del modelo.

## MCP

`mcp_server.py` es un servidor MCP por stdio, sin dependencias. Regístralo en tu agente así:

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

Un agente conectado de esta forma puede leer tensores, ver qué expertos usa un texto, medir el modelo y leer el registro. Las herramientas que editan, aunque sea por un momento, se rechazan fuera de la [jaula](internals.md#la-jaula).

Para conectar la IA que ya usas, [weights-mcp](https://github.com/Aero-by-AI/weights-mcp) es más fácil de instalar. Lee archivos GGUF y este panel, y puede editar el modelo en marcha si lo activas. Su edición solo se probó con un panel simulado.

| Herramientas | Para |
|---|---|
| `modelo_resumo`, `tensor_ler`, `tensor_estatisticas`, `mapa_de_camadas` | Leer los pesos |
| `ativacao`, `atlas_de_roteamento`, `conceitos` | Saber qué expertos trabajan en qué |
| `perfil_de_capacidade`, `testar_variantes`, `sinal_de_erro` | Medir el modelo |
| `diario`, `caderno`, `precedentes`, `placar` | Saber qué se probó ya |
| `desligar_e_ver`, `pular_camada`, `reduzir_posto`, `confirmar_edicao` | Probar una edición, solo en la jaula |
| `painel`, `nomes` | Leer lo que muestra una pestaña y encontrar una pestaña, un tensor o una ruta por su nombre. Solo cuando el servidor se ejecuta en la propia máquina del panel |
