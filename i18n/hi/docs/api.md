[English](../../../docs/api.md) · [中文](../../zh/docs/api.md) · **हिन्दी** · [Español](../../es/docs/api.md) · [العربية](../../ar/docs/api.md) · [Hrvatski](../../hr/docs/api.md) · [Български](../../bg/docs/api.md) · [Italiano](../../it/docs/api.md) · [Deutsch](../../de/docs/api.md)

# HTTP API, command line और MCP

वापस [documentation](README.md) पर।

पैनल जो कुछ करता है, सब `http://127.0.0.1:8198/api/NAME` से होकर जाता है। Parameters query string में या JSON body में जाते हैं, और जवाब JSON में आता है। Error `{"erro": "..."}` के रूप में आता है, status 400, 403 या 500 के साथ।

नाम पुर्तगाली में हैं। जिनकी आपको ज़रूरत है, उनका अनुवाद नीचे है। API अभी stable नहीं है: नाम बदल सकते हैं।

## कौन क्या call कर सकता है

| कौन | पढ़ और पूछ सकता है | Edit कर सकता है |
|---|---|---|
| `PESOS_REDES` में आने वाला कोई दूसरा कंप्यूटर | हाँ | हाँ |
| वही मशीन | हाँ | सिर्फ़ owner key के साथ |
| बाकी कोई भी | नहीं | नहीं |

Key पहली बार चालू होने पर बनती है। इसे `X-Pesos-Dono` header में भेजें:

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## पढ़ना

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| Route | Parameters | क्या लौटाता है |
|---|---|---|
| `estado` | | मॉडल, इंजन, मिले हुए tensor, क्या edit किया हुआ है (`editados`), history |
| `tensores` | | हर tensor: नाम, type, shape, bytes, address, edit हो सकता है या नहीं और edit किया हुआ है या नहीं |
| `ler` | `t` tensor, `linha` row, `bloco` block, `col` पहला column, `n` कितने | मेमोरी की values (`valores`) और फ़ाइल की values (`disco`), minimum, maximum, mean, norm |
| `estat` | `t`, `bloco` | एक block के statistics |
| `buscar` | `t`, `cond`, `a`, `b`, `nova` | खोज। `cond`: `igual` बराबर, `maior` बड़ा, `menor` छोटा, `entre` बीच में, `abs_maior`, `abs_menor`, `mudou` बदला हुआ, `nao_mudou`। `nova: false` पिछले नतीजों को ही filter करता है |
| `perguntar` | `texto`, `max_tokens` | मॉडल का जवाब (`resposta`) और इस्तेमाल हुए expert (`ativ`) |
| `diario` | `n` | Log की आख़िरी lines |
| `edicoes` | | Save किए गए edit |
| `exportar_estado` | `so_job` | Export की प्रगति (`job`), पहले से बनी कॉपियाँ और डिस्क की खाली जगह |

## Edit करना

| Route | Parameters | क्या करता है |
|---|---|---|
| `por` | `t`, `linha`, `coluna`, `bloco`, `valor` | एक value set करता है |
| `op` | `t`, `op`, `v`, `alcance`, `linha`, `bloco` | कई values बदलता है। `op`: `escala` multiply, `fixar` set, `somar` जोड़ना, `ruido` noise। `alcance`: `linha` row, `bloco` block, `tensor`, `achados` खोज के नतीजे |
| `linha_vetor` | `t`, `linha`, `vetor`, `modo` | पूरी row जोड़ता (`somar`) या लिखता (`fixar`) है |
| `copiar` | `t`, `bloco_o`, `destino`, `bloco_d` | एक block copy करता है |
| `desfazer` | | पिछला operation undo करता है |
| `restaurar` | `t`, या सब कुछ के लिए `tudo` | फ़ाइल से मूल वापस copy करता है |
| `restauro_referencia` | | मूल मॉडल को चार तय सवालों पर दो बार मापता है और उसे reference के रूप में सहेजता है |
| `restauro_verificar` | | कोई weight नहीं बदलता। तीन अलग नतीजे देता है: `pesos` (weights), `saida` (मॉडल का जवाब) और `estado` (panel की सहेजी हुई स्थिति) |
| `conferir_escrita` | | पिछले write ने मेमोरी में जो बदला, उसकी तुलना माँगे गए बदलाव से करता है |
| `direcao_alvos` | `arquivo` | दिशा वाली कोई फ़ाइल किन tensor में लिखेगी, उसे लगाने से पहले |
| `salvar`, `carregar`, `apagar_edicao` | `nome` | Edit को save, लोड या delete करता है |
| `exportar` | `modo`, `nome` | Edit को GGUF में लिखता है। `modo`: `nova` नई कॉपी, `copia` export की गई कॉपी को अपडेट करना, `modelo` लोड की हुई फ़ाइल खुद। `nome` कॉपी का नाम है |
| `reserva` | `quem`, `oque`, `pid`, `soltar` | ऐसी स्क्रिप्ट के लिए weights रोककर रखता है जो कई requests में edit करती है। Process `pid` ख़त्म होने पर यह छूट जाता है |

एक स्क्रिप्ट जो किसी edit को मापती है और weights हमेशा लौटा देती है:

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

## टैब के routes

हर टैब के अपने routes हैं, जिनके आगे उसका नाम लगता है। `*_estado` टैब और उसके job की state लौटाता है, और इसे बार-बार poll करना सुरक्षित है।

| टैब | Routes |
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
| Partial load | `partial_load_estado`, `_camadas`, `_medir`, `_gravar`, `_guardar`, `_analisar`, `_criar`, `_puxar`, `_esvaziar` और दूसरे |
| Debugger | `debugger_estado`, `_esperar`, `_rodar`, `_paradas`, `_pausar`, `_comando` |
| Trace टैब | `trace_estado`, `_perguntar`, `_parar`, `_modelos`, `_decidir`, `_comparar`, `_breakpoint`, `_nuvem`, `_toque` और दूसरे |
| Agent sandbox | `agent_sandbox_*`, `grader_*`, `conhecer_*`, `caminho_*`, `sandbox_*` |
| जवाब देखने वाले टैब | `layer_tracks_estado`, `edit_timeline_estado`, `edit_timeline_trecho`। Answer grid, Expert board और Word circuit Trace के routes इस्तेमाल करते हैं |
| Capture इंजन | `attention_heads_estado`, `_ler`, `_escanear`, `_medir`, `_desligar`; `creativity_estado`, `_rodar`, `_parar`; `layer_translator_estado`, `_abrir`, `_ler`, `_coletar`, `_treinar`, `_parar`; `circuit_maker_*` |
| मॉडल को पढ़ना | `model_inspection_*`, `architecture_3d_*`, `finetune_diff_*`, `weight_shapes_*`, `moe_scanner_*`, `tensor_map_*`, `word_set_*`, `coord_tokens_*`, `part_cards_*`, `model_manual_estado`, `retention_map_*`, `layer_twins_*`, `token_experts_*`, `ple_reader_*`, `subject_map_*` |
| Edit करना | `fix_answer_estado`, `_iniciar`, `_parar`, `_abrir`; `diff_repair_estado`, `_comparar`, `_procurar`, `_parar`, `_copiar`, `_desfazer`, `_medir`, `_salvar`, `_casos` |
| Edit को मापना | `damage_map_estado`, `_iniciar`, `_parar`, `_bateria`; `effect_test_*`, `edit_dose_*`, `edit_pair_*`, `edit_bisect_*`, `layer_restore_*`, `family_effect_*` |

आम verbs: `criar` बनाना, `ligar` चालू या बंद करना, `apagar` delete करना, `testar` test करना, `medir` मापना, `iniciar` शुरू करना, `parar` रोकना।

## Command line

पैनल के बिना चलती है, मॉडल वाली मशीन पर, root के तौर पर:

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

एक से ज़्यादा मॉडल चल रहे हों, तो command से पहले `--pid N` लगाकर process चुनें।

पैनल चल रहा हो तो command line से न लिखें। पैनल edit की अपनी सूची रखता है और उसे यह बदलाव नहीं दिखेगा, और command line मॉडल का पोर्ट बंद नहीं करती।

## MCP

`mcp_server.py` stdio पर चलने वाला MCP server है, बिना किसी dependency के। इसे अपने agent में ऐसे register करें:

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

इस तरह जुड़ा agent tensor पढ़ सकता है, देख सकता है कि कोई टेक्स्ट कौन-से expert इस्तेमाल करता है, मॉडल को माप सकता है और log पढ़ सकता है। जो tools edit करते हैं, चाहे पल भर के लिए ही, उन्हें [cage](internals.md#cage) के बाहर मना कर दिया जाता है।

आप जो AI पहले से इस्तेमाल करते हैं, उसे जोड़ने के लिए [weights-mcp](https://github.com/Aero-by-AI/weights-mcp) install करना ज़्यादा आसान है। यह GGUF फ़ाइलें और यह पैनल पढ़ता है, और चालू करने पर चल रहे मॉडल को edit कर सकता है। इसकी editing सिर्फ़ एक नकली (simulated) पैनल पर जाँची गई है।

| Tools | किस लिए |
|---|---|
| `modelo_resumo`, `tensor_ler`, `tensor_estatisticas`, `mapa_de_camadas` | Weights पढ़ना |
| `ativacao`, `atlas_de_roteamento`, `conceitos` | कौन-से expert किस पर काम करते हैं |
| `perfil_de_capacidade`, `testar_variantes`, `sinal_de_erro` | मॉडल को मापना |
| `diario`, `caderno`, `precedentes`, `placar` | पहले क्या-क्या आज़माया जा चुका है |
| `desligar_e_ver`, `pular_camada`, `reduzir_posto`, `confirmar_edicao` | किसी edit को test करना, सिर्फ़ cage के अंदर |
| `painel`, `nomes` | कोई टैब क्या दिखा रहा है यह पढ़ना, और नाम से टैब, tensor या route ढूँढना। सिर्फ़ तब, जब सर्वर पैनल वाली मशीन पर ही चल रहा हो |
