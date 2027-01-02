[English](../../../docs/api.md) · [中文](../../zh/docs/api.md) · [हिन्दी](../../hi/docs/api.md) · [Español](../../es/docs/api.md) · [العربية](../../ar/docs/api.md) · [Hrvatski](../../hr/docs/api.md) · **Български** · [Italiano](../../it/docs/api.md) · [Deutsch](../../de/docs/api.md)

# HTTP API, команден ред и MCP

Обратно към [документацията](README.md).

Всичко, което панелът прави, минава през `http://127.0.0.1:8198/api/NAME`. Параметрите се подават в query string или в JSON тяло, а отговорът е JSON. Грешките идват като `{"erro": "..."}` със статус 400, 403 или 500.

Имената са на португалски. Тези, които ви трябват, са преведени по-долу. API още не е стабилен: имената може да се променят.

## Кой какво може да извиква

| Кой извиква | Може да чете и да пита | Може да редактира |
|---|---|---|
| Друг компютър от `PESOS_REDES` | Да | Да |
| Същата машина | Да | Само с ключа на собственика |
| Всеки друг | Не | Не |

Ключът се създава при първото стартиране. Изпращайте го в заглавката `X-Pesos-Dono`:

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## Четене

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| Маршрут | Параметри | Връща |
|---|---|---|
| `estado` | | Модел, енджин, намерени тензори, какво е редактирано (`editados`), история |
| `tensores` | | Всички тензори: име, тип, форма, байтове, адрес, дали може да се редактира и дали е редактиран |
| `ler` | `t` тензор, `linha` ред, `bloco` блок, `col` първа колона, `n` колко | Стойностите в паметта (`valores`) и във файла (`disco`), минимум, максимум, средно, норма |
| `estat` | `t`, `bloco` | Статистика за блок |
| `buscar` | `t`, `cond`, `a`, `b`, `nova` | Търсене. `cond`: `igual` равно, `maior` по-голямо, `menor` по-малко, `entre` между, `abs_maior`, `abs_menor`, `mudou` променено, `nao_mudou`. `nova: false` филтрира последните намерени |
| `perguntar` | `texto`, `max_tokens` | Отговора на модела (`resposta`) и използваните експерти (`ativ`) |
| `diario` | `n` | Последните редове от лога |
| `edicoes` | | Запазените редакции |
| `exportar_estado` | `so_job` | Напредъкът на експорта (`job`), вече направените копия и свободното място на диска |

## Редактиране

| Маршрут | Параметри | Какво прави |
|---|---|---|
| `por` | `t`, `linha`, `coluna`, `bloco`, `valor` | Задава една стойност |
| `op` | `t`, `op`, `v`, `alcance`, `linha`, `bloco` | Променя много стойности. `op`: `escala` умножава, `fixar` задава, `somar` събира, `ruido` добавя шум. `alcance`: `linha` ред, `bloco` блок, `tensor`, `achados` намереното при търсене |
| `linha_vetor` | `t`, `linha`, `vetor`, `modo` | Прибавя към цял ред (`somar`) или го записва (`fixar`) |
| `copiar` | `t`, `bloco_o`, `destino`, `bloco_d` | Копира блок |
| `desfazer` | | Връща последната операция |
| `restaurar` | `t` или `tudo` за всичко | Копира оригинала обратно от файла |
| `restauro_referencia` | | Измерва два пъти оригиналния модел с четири постоянни въпроса и го пази като еталон |
| `restauro_verificar` | | Не променя нито едно тегло. Връща три отделни резултата: `pesos` (тегла), `saida` (отговор на модела) и `estado` (запазено състояние на панела) |
| `conferir_escrita` | | Сравнява какво е променил последният запис в паметта с това, което е било поискано |
| `direcao_alvos` | `arquivo` | В кои тензори би писал файл с посока, преди да го приложите |
| `salvar`, `carregar`, `apagar_edicao` | `nome` | Запазва, зарежда или изтрива редакция |
| `exportar` | `modo`, `nome` | Записва редакцията в GGUF. `modo`: `nova` ново копие, `copia` обновяване на експортирано копие, `modelo` самият зареден файл. `nome` е името на копието |
| `reserva` | `quem`, `oque`, `pid`, `soltar` | Резервира теглата за скрипт, който редактира с няколко заявки. Освобождава се, ако процесът `pid` приключи |

Скрипт, който измерва редакция и винаги връща теглата:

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

## Маршрути на разделите

Всеки раздел има собствени маршрути, които започват с името му. `*_estado` връща състоянието на раздела и на задачата му и може спокойно да се извиква периодично.

| Раздел | Маршрути |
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
| Partial load | `partial_load_estado`, `_camadas`, `_medir`, `_gravar`, `_guardar`, `_analisar`, `_criar`, `_puxar`, `_esvaziar` и други |
| Debugger | `debugger_estado`, `_esperar`, `_rodar`, `_paradas`, `_pausar`, `_comando` |
| Разделите Trace | `trace_estado`, `_perguntar`, `_parar`, `_modelos`, `_decidir`, `_comparar`, `_breakpoint`, `_nuvem`, `_toque` и други |
| Agent sandbox | `agent_sandbox_*`, `grader_*`, `conhecer_*`, `caminho_*`, `sandbox_*` |
| Изгледи на отговора | `layer_tracks_estado`, `edit_timeline_estado`, `edit_timeline_trecho`. Answer grid, Expert board и Word circuit използват маршрутите на Trace |
| Енджин за прихващане | `attention_heads_estado`, `_ler`, `_escanear`, `_medir`, `_desligar`; `creativity_estado`, `_rodar`, `_parar`; `layer_translator_estado`, `_abrir`, `_ler`, `_coletar`, `_treinar`, `_parar`; `circuit_maker_*` |
| Четене на модела | `model_inspection_*`, `architecture_3d_*`, `finetune_diff_*`, `weight_shapes_*`, `moe_scanner_*`, `tensor_map_*`, `word_set_*`, `coord_tokens_*`, `part_cards_*`, `model_manual_estado`, `retention_map_*`, `layer_twins_*`, `token_experts_*`, `ple_reader_*`, `subject_map_*` |
| Създаване на редакция | `fix_answer_estado`, `_iniciar`, `_parar`, `_abrir`; `diff_repair_estado`, `_comparar`, `_procurar`, `_parar`, `_copiar`, `_desfazer`, `_medir`, `_salvar`, `_casos` |
| Измерване на редакция | `damage_map_estado`, `_iniciar`, `_parar`, `_bateria`; `effect_test_*`, `edit_dose_*`, `edit_pair_*`, `edit_bisect_*`, `layer_restore_*`, `family_effect_*` |

Чести глаголи: `criar` създаване, `ligar` включване или изключване, `apagar` изтриване, `testar` тестване, `medir` измерване, `iniciar` стартиране, `parar` спиране.

## Команден ред

Работи без панела, на машината на модела, като root:

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

`--pid N`, поставено преди командата, избира процеса, когато работи повече от един модел.

Не пишете от командния ред, докато панелът работи. Панелът води свой списък с редакциите и няма да види промяната, а командният ред не затваря порта на модела.

## MCP

`mcp_server.py` е MCP сървър през stdio, без зависимости. Регистрирайте го в агента си така:

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

Свързан по този начин агент може да чете тензори, да вижда кои експерти използва даден текст, да измерва модела и да чете лога. Инструментите, които редактират, дори за момент, се отказват извън [клетката](internals.md#клетката).

За да свържете изкуствения интелект, който вече използвате, [weights-mcp](https://github.com/Aero-by-AI/weights-mcp) се инсталира по-лесно. Чете GGUF файлове и този панел и може да редактира работещия модел, ако включите това. Редактирането е изпробвано само със симулиран панел.

| Инструменти | За какво |
|---|---|
| `modelo_resumo`, `tensor_ler`, `tensor_estatisticas`, `mapa_de_camadas` | Четене на теглата |
| `ativacao`, `atlas_de_roteamento`, `conceitos` | Кои експерти по какво работят |
| `perfil_de_capacidade`, `testar_variantes`, `sinal_de_erro` | Измерване на модела |
| `diario`, `caderno`, `precedentes`, `placar` | Какво вече е пробвано |
| `desligar_e_ver`, `pular_camada`, `reduzir_posto`, `confirmar_edicao` | Тестване на редакция, само в клетката |
| `painel`, `nomes` | Четене на това, което показва даден раздел, и намиране на раздел, тензор или маршрут по име. Само когато сървърът работи на машината на самия панел |
