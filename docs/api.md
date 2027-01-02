**English** · [中文](../i18n/zh/docs/api.md) · [हिन्दी](../i18n/hi/docs/api.md) · [Español](../i18n/es/docs/api.md) · [العربية](../i18n/ar/docs/api.md) · [Hrvatski](../i18n/hr/docs/api.md) · [Български](../i18n/bg/docs/api.md) · [Italiano](../i18n/it/docs/api.md) · [Deutsch](../i18n/de/docs/api.md)

# HTTP API, command line and MCP

Back to the [documentation](README.md).

Everything the panel does goes through `http://127.0.0.1:8198/api/NAME`. Parameters go in the query string or in a JSON body, and the answer is JSON. An error comes as `{"erro": "..."}` with status 400, 403 or 500.

Names are in Portuguese. The ones you need are translated below. The API is not stable yet: names may change.

## Who may call what

| Caller | May read and ask | May edit |
|---|---|---|
| Another computer in `PESOS_REDES` | Yes | Yes |
| The same machine | Yes | Only with the owner key |
| Anyone else | No | No |

The key is created on the first start. Send it in the `X-Pesos-Dono` header:

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## Read

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| Route | Parameters | Returns |
|---|---|---|
| `estado` | | Model, engine, tensors found, what is edited (`editados`), history |
| `tensores` | | Every tensor: name, type, shape, bytes, address, whether it can be edited and is edited |
| `ler` | `t` tensor, `linha` row, `bloco` block, `col` first column, `n` how many | Values in memory (`valores`) and in the file (`disco`), minimum, maximum, mean, norm |
| `estat` | `t`, `bloco` | Statistics of a block |
| `buscar` | `t`, `cond`, `a`, `b`, `nova` | Search. `cond`: `igual` equal, `maior` greater, `menor` less, `entre` between, `abs_maior`, `abs_menor`, `mudou` changed, `nao_mudou`. `nova: false` filters the last hits |
| `perguntar` | `texto`, `max_tokens` | The model's answer (`resposta`) and the experts used (`ativ`) |
| `diario` | `n` | Last lines of the log |
| `edicoes` | | Saved edits |
| `exportar_estado` | `so_job` | Progress of the export (`job`), the copies already made and the free disk space |

## Edit

| Route | Parameters | Does |
|---|---|---|
| `por` | `t`, `linha`, `coluna`, `bloco`, `valor` | Sets one value |
| `op` | `t`, `op`, `v`, `alcance`, `linha`, `bloco` | Changes many. `op`: `escala` multiply, `fixar` set, `somar` add, `ruido` noise. `alcance`: `linha` row, `bloco` block, `tensor`, `achados` search hits |
| `linha_vetor` | `t`, `linha`, `vetor`, `modo` | Adds (`somar`) or writes (`fixar`) a whole row |
| `copiar` | `t`, `bloco_o`, `destino`, `bloco_d` | Copies a block |
| `desfazer` | | Undoes the last operation |
| `restaurar` | `t`, or `tudo` for everything | Copies the original back from the file |
| `restauro_referencia` | | Measures the original model twice on four fixed questions and keeps it as the reference |
| `restauro_verificar` | | Changes no weight. Returns three separate results: `pesos` (weights), `saida` (model output) and `estado` (saved panel state) |
| `conferir_escrita` | | Compares what the last write changed in memory with what was asked |
| `direcao_alvos` | `arquivo` | Which tensors a direction file would write to, before you apply it |
| `salvar`, `carregar`, `apagar_edicao` | `nome` | Saves, loads or deletes an edit |
| `exportar` | `modo`, `nome` | Writes the edit to a GGUF. `modo`: `nova` new copy, `copia` update an exported copy, `modelo` the loaded file itself. `nome` is the name of the copy |
| `reserva` | `quem`, `oque`, `pid`, `soltar` | Holds the weights for a script that edits in several requests. It is released if process `pid` ends |

A script that measures an edit, always giving the weights back:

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

## Routes of the tabs

Each tab has its own routes, with its name in front. `*_estado` returns the state of the tab and of its job, and is safe to poll.

| Tab | Routes |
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
| Partial load | `partial_load_estado`, `_camadas`, `_medir`, `_gravar`, `_guardar`, `_analisar`, `_criar`, `_puxar`, `_esvaziar` and others |
| Debugger | `debugger_estado`, `_esperar`, `_rodar`, `_paradas`, `_pausar`, `_comando` |
| Trace tabs | `trace_estado`, `_perguntar`, `_parar`, `_modelos`, `_decidir`, `_comparar`, `_breakpoint`, `_nuvem`, `_toque` and others |
| Agent sandbox | `agent_sandbox_*`, `grader_*`, `conhecer_*`, `caminho_*`, `sandbox_*` |
| Answer views | `layer_tracks_estado`, `edit_timeline_estado`, `edit_timeline_trecho`. Answer grid, Expert board and Word circuit use the Trace routes |
| Capture engine | `attention_heads_estado`, `_ler`, `_escanear`, `_medir`, `_desligar`; `creativity_estado`, `_rodar`, `_parar`; `layer_translator_estado`, `_abrir`, `_ler`, `_coletar`, `_treinar`, `_parar`; `circuit_maker_*` |
| Reading the model | `model_inspection_*`, `architecture_3d_*`, `finetune_diff_*`, `weight_shapes_*`, `moe_scanner_*`, `tensor_map_*`, `word_set_*`, `coord_tokens_*`, `part_cards_*`, `model_manual_estado`, `retention_map_*`, `layer_twins_*`, `token_experts_*`, `ple_reader_*`, `subject_map_*` |
| Making an edit | `fix_answer_estado`, `_iniciar`, `_parar`, `_abrir`; `diff_repair_estado`, `_comparar`, `_procurar`, `_parar`, `_copiar`, `_desfazer`, `_medir`, `_salvar`, `_casos` |
| Measuring an edit | `damage_map_estado`, `_iniciar`, `_parar`, `_bateria`; `effect_test_*`, `edit_dose_*`, `edit_pair_*`, `edit_bisect_*`, `layer_restore_*`, `family_effect_*` |

Common verbs: `criar` create, `ligar` switch on or off, `apagar` delete, `testar` test, `medir` measure, `iniciar` start, `parar` stop.

## Command line

Works without the panel, on the model's machine, as root:

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

`--pid N`, before the command, picks the process when more than one model is running.

Do not write from the command line while the panel is running. The panel keeps its own list of edits and would not see the change, and the command line does not close the model's port.

## MCP

`mcp_server.py` is an MCP server over stdio, with no dependencies. Register it in your agent as:

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

An agent connected this way can read tensors, see which experts a text uses, measure the model and read the log. Tools that edit, even for a moment, are refused outside the [cage](internals.md#the-cage).

To connect the AI you already use, [weights-mcp](https://github.com/Aero-by-AI/weights-mcp) is easier to install. It reads GGUF files and this panel, and can edit the running model if you turn that on. Its editing was tested only against a simulated panel.

| Tools | For |
|---|---|
| `modelo_resumo`, `tensor_ler`, `tensor_estatisticas`, `mapa_de_camadas` | Reading the weights |
| `ativacao`, `atlas_de_roteamento`, `conceitos` | Which experts work on what |
| `perfil_de_capacidade`, `testar_variantes`, `sinal_de_erro` | Measuring the model |
| `diario`, `caderno`, `precedentes`, `placar` | What was already tried |
| `desligar_e_ver`, `pular_camada`, `reduzir_posto`, `confirmar_edicao` | Testing an edit, in the cage only |
| `painel`, `nomes` | Reading what a tab shows, and finding a tab, tensor or route by name. Only when the server runs on the panel's own machine |
