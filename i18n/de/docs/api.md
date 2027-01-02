[English](../../../docs/api.md) · [中文](../../zh/docs/api.md) · [हिन्दी](../../hi/docs/api.md) · [Español](../../es/docs/api.md) · [العربية](../../ar/docs/api.md) · [Hrvatski](../../hr/docs/api.md) · [Български](../../bg/docs/api.md) · [Italiano](../../it/docs/api.md) · **Deutsch**

# HTTP-API, Kommandozeile und MCP

Zurück zur [Dokumentation](README.md).

Alles, was das Panel tut, läuft über `http://127.0.0.1:8198/api/NAME`. Parameter stehen im Query-String oder in einem JSON-Body, und die Antwort ist JSON. Ein Fehler kommt als `{"erro": "..."}` mit Status 400, 403 oder 500.

Die Namen sind auf Portugiesisch. Die, die du brauchst, sind unten übersetzt. Die API ist noch nicht stabil: Namen können sich ändern.

## Wer was aufrufen darf

| Aufrufer | Darf lesen und fragen | Darf bearbeiten |
|---|---|---|
| Ein anderer Rechner in `PESOS_REDES` | Ja | Ja |
| Derselbe Rechner | Ja | Nur mit dem Eigentümerschlüssel |
| Alle anderen | Nein | Nein |

Der Schlüssel wird beim ersten Start erzeugt. Schick ihn im Header `X-Pesos-Dono` mit:

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## Lesen

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| Route | Parameter | Liefert |
|---|---|---|
| `estado` | | Modell, Engine, gefundene Tensoren, was bearbeitet ist (`editados`), Verlauf |
| `tensores` | | Jeden Tensor: Name, Typ, Form, Bytes, Adresse, ob er sich bearbeiten lässt und ob er bearbeitet ist |
| `ler` | `t` Tensor, `linha` Zeile, `bloco` Block, `col` erste Spalte, `n` wie viele | Werte im Speicher (`valores`) und in der Datei (`disco`), Minimum, Maximum, Mittelwert, Norm |
| `estat` | `t`, `bloco` | Statistik eines Blocks |
| `buscar` | `t`, `cond`, `a`, `b`, `nova` | Suche. `cond`: `igual` gleich, `maior` größer, `menor` kleiner, `entre` zwischen, `abs_maior`, `abs_menor`, `mudou` geändert, `nao_mudou`. `nova: false` filtert die letzten Treffer |
| `perguntar` | `texto`, `max_tokens` | Die Antwort des Modells (`resposta`) und die benutzten Experten (`ativ`) |
| `diario` | `n` | Die letzten Zeilen des Logs |
| `edicoes` | | Gespeicherte Änderungen |
| `exportar_estado` | `so_job` | Fortschritt des Exports (`job`), die vorhandenen Kopien und der freie Speicherplatz |

## Bearbeiten

| Route | Parameter | Tut |
|---|---|---|
| `por` | `t`, `linha`, `coluna`, `bloco`, `valor` | Setzt einen Wert |
| `op` | `t`, `op`, `v`, `alcance`, `linha`, `bloco` | Ändert viele. `op`: `escala` multiplizieren, `fixar` setzen, `somar` addieren, `ruido` Rauschen. `alcance`: `linha` Zeile, `bloco` Block, `tensor`, `achados` Suchtreffer |
| `linha_vetor` | `t`, `linha`, `vetor`, `modo` | Addiert (`somar`) oder schreibt (`fixar`) eine ganze Zeile |
| `copiar` | `t`, `bloco_o`, `destino`, `bloco_d` | Kopiert einen Block |
| `desfazer` | | Macht die letzte Operation rückgängig |
| `restaurar` | `t` oder `tudo` für alles | Kopiert das Original aus der Datei zurück |
| `restauro_referencia` | | Misst das Originalmodell zweimal mit vier festen Fragen und speichert das als Referenz |
| `restauro_verificar` | | Ändert kein Gewicht. Liefert drei getrennte Ergebnisse: `pesos` (Gewichte), `saida` (Antwort des Modells) und `estado` (gespeicherter Zustand des Panels) |
| `conferir_escrita` | | Vergleicht, was der letzte Schreibzugriff im Speicher geändert hat, mit dem, was verlangt war |
| `direcao_alvos` | `arquivo` | In welche Tensoren eine Richtungsdatei schreiben würde, bevor du sie anwendest |
| `salvar`, `carregar`, `apagar_edicao` | `nome` | Speichert, lädt oder löscht eine Änderung |
| `exportar` | `modo`, `nome` | Schreibt die Änderung in eine GGUF. `modo`: `nova` neue Kopie, `copia` exportierte Kopie aktualisieren, `modelo` die geladene Datei selbst. `nome` ist der Name der Kopie |
| `reserva` | `quem`, `oque`, `pid`, `soltar` | Reserviert die Gewichte für ein Skript, das in mehreren Anfragen bearbeitet. Die Reservierung wird frei, wenn der Prozess `pid` endet |

Ein Skript, das eine Änderung misst und die Gewichte in jedem Fall wiederherstellt:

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

## Routen der Tabs

Jeder Tab hat eigene Routen, denen sein Name vorangestellt ist. `*_estado` liefert den Zustand des Tabs und seines Jobs und lässt sich bedenkenlos pollen.

| Tab | Routen |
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
| Partial load | `partial_load_estado`, `_camadas`, `_medir`, `_gravar`, `_guardar`, `_analisar`, `_criar`, `_puxar`, `_esvaziar` und weitere |
| Debugger | `debugger_estado`, `_esperar`, `_rodar`, `_paradas`, `_pausar`, `_comando` |
| Trace-Tabs | `trace_estado`, `_perguntar`, `_parar`, `_modelos`, `_decidir`, `_comparar`, `_breakpoint`, `_nuvem`, `_toque` und weitere |
| Agent sandbox | `agent_sandbox_*`, `grader_*`, `conhecer_*`, `caminho_*`, `sandbox_*` |
| Ansichten einer Antwort | `layer_tracks_estado`, `edit_timeline_estado`, `edit_timeline_trecho`. Answer grid, Expert board und Word circuit benutzen die Trace-Routen |
| Capture-Engine | `attention_heads_estado`, `_ler`, `_escanear`, `_medir`, `_desligar`; `creativity_estado`, `_rodar`, `_parar`; `layer_translator_estado`, `_abrir`, `_ler`, `_coletar`, `_treinar`, `_parar`; `circuit_maker_*` |
| Das Modell lesen | `model_inspection_*`, `architecture_3d_*`, `finetune_diff_*`, `weight_shapes_*`, `moe_scanner_*`, `tensor_map_*`, `word_set_*`, `coord_tokens_*`, `part_cards_*`, `model_manual_estado`, `retention_map_*`, `layer_twins_*`, `token_experts_*`, `ple_reader_*`, `subject_map_*` |
| Eine Änderung machen | `fix_answer_estado`, `_iniciar`, `_parar`, `_abrir`; `diff_repair_estado`, `_comparar`, `_procurar`, `_parar`, `_copiar`, `_desfazer`, `_medir`, `_salvar`, `_casos` |
| Eine Änderung messen | `damage_map_estado`, `_iniciar`, `_parar`, `_bateria`; `effect_test_*`, `edit_dose_*`, `edit_pair_*`, `edit_bisect_*`, `layer_restore_*`, `family_effect_*` |

Häufige Verben: `criar` erstellen, `ligar` ein- oder ausschalten, `apagar` löschen, `testar` testen, `medir` messen, `iniciar` starten, `parar` anhalten.

## Kommandozeile

Funktioniert ohne das Panel, auf dem Rechner des Modells, als root:

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

`--pid N` vor dem Befehl wählt den Prozess aus, wenn mehr als ein Modell läuft.

Schreib nicht über die Kommandozeile, während das Panel läuft. Das Panel führt seine eigene Liste der Änderungen und würde die neue nicht sehen, und die Kommandozeile schließt den Port des Modells nicht.

## MCP

`mcp_server.py` ist ein MCP-Server über stdio, ohne Abhängigkeiten. Registriere ihn in deinem Agenten so:

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

Ein so angebundener Agent kann Tensoren lesen, sehen, welche Experten ein Text benutzt, das Modell messen und das Log lesen. Tools, die etwas ändern, und sei es nur für einen Moment, werden außerhalb des [Käfigs](internals.md#der-käfig) abgelehnt.

Um die KI anzubinden, die du bereits nutzt, ist [weights-mcp](https://github.com/Aero-by-AI/weights-mcp) einfacher zu installieren. Es liest GGUF-Dateien und dieses Panel und kann das laufende Modell bearbeiten, wenn du das einschaltest. Das Bearbeiten wurde nur mit einem simulierten Panel getestet.

| Tools | Wofür |
|---|---|
| `modelo_resumo`, `tensor_ler`, `tensor_estatisticas`, `mapa_de_camadas` | Die Gewichte lesen |
| `ativacao`, `atlas_de_roteamento`, `conceitos` | Welche Experten woran arbeiten |
| `perfil_de_capacidade`, `testar_variantes`, `sinal_de_erro` | Das Modell messen |
| `diario`, `caderno`, `precedentes`, `placar` | Was schon versucht wurde |
| `desligar_e_ver`, `pular_camada`, `reduzir_posto`, `confirmar_edicao` | Eine Änderung testen, nur im Käfig |
| `painel`, `nomes` | Lesen, was ein Tab anzeigt, und einen Tab, einen Tensor oder eine Route nach Namen finden. Nur wenn der Server auf dem Rechner des Panels selbst läuft |
