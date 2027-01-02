[English](../../../docs/api.md) · [中文](../../zh/docs/api.md) · [हिन्दी](../../hi/docs/api.md) · [Español](../../es/docs/api.md) · [العربية](../../ar/docs/api.md) · [Hrvatski](../../hr/docs/api.md) · [Български](../../bg/docs/api.md) · **Italiano** · [Deutsch](../../de/docs/api.md)

# API HTTP, riga di comando e MCP

Torna alla [documentazione](README.md).

Tutto quello che fa il pannello passa da `http://127.0.0.1:8198/api/NAME`. I parametri vanno nella query string o in un corpo JSON, e la risposta è in JSON. Un errore arriva come `{"erro": "..."}` con stato 400, 403 o 500.

I nomi sono in portoghese. Quelli che ti servono sono tradotti qui sotto. L'API non è ancora stabile: i nomi possono cambiare.

## Chi può chiamare che cosa

| Chi chiama | Può leggere e fare domande | Può modificare |
|---|---|---|
| Un altro computer in `PESOS_REDES` | Sì | Sì |
| La stessa macchina | Sì | Solo con la chiave del proprietario |
| Chiunque altro | No | No |

La chiave viene creata al primo avvio. Inviala nell'header `X-Pesos-Dono`:

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## Leggere

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| Route | Parametri | Restituisce |
|---|---|---|
| `estado` | | Modello, motore, tensori trovati, che cosa è modificato (`editados`), cronologia |
| `tensores` | | Tutti i tensori: nome, tipo, forma, byte, indirizzo, se si può modificare e se è modificato |
| `ler` | `t` tensore, `linha` riga, `bloco` blocco, `col` prima colonna, `n` quanti | Valori in memoria (`valores`) e nel file (`disco`), minimo, massimo, media, norma |
| `estat` | `t`, `bloco` | Statistiche di un blocco |
| `buscar` | `t`, `cond`, `a`, `b`, `nova` | Ricerca. `cond`: `igual` uguale, `maior` maggiore, `menor` minore, `entre` compreso tra, `abs_maior`, `abs_menor`, `mudou` cambiato, `nao_mudou`. `nova: false` filtra gli ultimi risultati |
| `perguntar` | `texto`, `max_tokens` | La risposta del modello (`resposta`) e gli esperti usati (`ativ`) |
| `diario` | `n` | Ultime righe del log |
| `edicoes` | | Modifiche salvate |
| `exportar_estado` | `so_job` | Avanzamento dell'esportazione (`job`), le copie già fatte e lo spazio libero su disco |

## Modificare

| Route | Parametri | Che cosa fa |
|---|---|---|
| `por` | `t`, `linha`, `coluna`, `bloco`, `valor` | Imposta un valore |
| `op` | `t`, `op`, `v`, `alcance`, `linha`, `bloco` | Ne cambia molti. `op`: `escala` moltiplica, `fixar` imposta, `somar` somma, `ruido` rumore. `alcance`: `linha` riga, `bloco` blocco, `tensor`, `achados` risultati della ricerca |
| `linha_vetor` | `t`, `linha`, `vetor`, `modo` | Somma (`somar`) o scrive (`fixar`) una riga intera |
| `copiar` | `t`, `bloco_o`, `destino`, `bloco_d` | Copia un blocco |
| `desfazer` | | Annulla l'ultima operazione |
| `restaurar` | `t`, oppure `tudo` per tutto | Ricopia l'originale dal file |
| `restauro_referencia` | | Misura due volte il modello originale su quattro domande fisse e lo conserva come riferimento |
| `restauro_verificar` | | Non cambia alcun peso. Restituisce tre risultati separati: `pesos` (pesi), `saida` (risposta del modello) ed `estado` (stato salvato del pannello) |
| `conferir_escrita` | | Confronta ciò che l'ultima scrittura ha cambiato in memoria con ciò che era stato chiesto |
| `direcao_alvos` | `arquivo` | In quali tensori scriverebbe un file di direzione, prima che tu lo applichi |
| `salvar`, `carregar`, `apagar_edicao` | `nome` | Salva, carica o elimina una modifica |
| `exportar` | `modo`, `nome` | Scrive la modifica in un GGUF. `modo`: `nova` copia nuova, `copia` aggiorna una copia esportata, `modelo` il file caricato stesso. `nome` è il nome della copia |
| `reserva` | `quem`, `oque`, `pid`, `soltar` | Riserva i pesi a uno script che modifica in più richieste. Viene rilasciata se il processo `pid` termina |

Uno script che misura una modifica e rimette sempre a posto i pesi:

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

## Route delle schede

Ogni scheda ha le proprie route, con il suo nome davanti. `*_estado` restituisce lo stato della scheda e del suo lavoro, e puoi interrogarla di continuo senza rischi.

| Scheda | Route |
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
| Partial load | `partial_load_estado`, `_camadas`, `_medir`, `_gravar`, `_guardar`, `_analisar`, `_criar`, `_puxar`, `_esvaziar` e altre |
| Debugger | `debugger_estado`, `_esperar`, `_rodar`, `_paradas`, `_pausar`, `_comando` |
| Schede Trace | `trace_estado`, `_perguntar`, `_parar`, `_modelos`, `_decidir`, `_comparar`, `_breakpoint`, `_nuvem`, `_toque` e altre |
| Agent sandbox | `agent_sandbox_*`, `grader_*`, `conhecer_*`, `caminho_*`, `sandbox_*` |
| Viste di una risposta | `layer_tracks_estado`, `edit_timeline_estado`, `edit_timeline_trecho`. Answer grid, Expert board e Word circuit usano le route di Trace |
| Motore di cattura | `attention_heads_estado`, `_ler`, `_escanear`, `_medir`, `_desligar`; `creativity_estado`, `_rodar`, `_parar`; `layer_translator_estado`, `_abrir`, `_ler`, `_coletar`, `_treinar`, `_parar`; `circuit_maker_*` |
| Leggere il modello | `model_inspection_*`, `architecture_3d_*`, `finetune_diff_*`, `weight_shapes_*`, `moe_scanner_*`, `tensor_map_*`, `word_set_*`, `coord_tokens_*`, `part_cards_*`, `model_manual_estado`, `retention_map_*`, `layer_twins_*`, `token_experts_*`, `ple_reader_*`, `subject_map_*` |
| Fare una modifica | `fix_answer_estado`, `_iniciar`, `_parar`, `_abrir`; `diff_repair_estado`, `_comparar`, `_procurar`, `_parar`, `_copiar`, `_desfazer`, `_medir`, `_salvar`, `_casos` |
| Misurare una modifica | `damage_map_estado`, `_iniciar`, `_parar`, `_bateria`; `effect_test_*`, `edit_dose_*`, `edit_pair_*`, `edit_bisect_*`, `layer_restore_*`, `family_effect_*` |

Verbi comuni: `criar` creare, `ligar` attivare o disattivare, `apagar` eliminare, `testar` provare, `medir` misurare, `iniciar` avviare, `parar` fermare.

## Riga di comando

Funziona senza il pannello, sulla macchina del modello, come root:

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

`--pid N`, prima del comando, sceglie il processo quando è in esecuzione più di un modello.

Non scrivere dalla riga di comando mentre il pannello è in esecuzione. Il pannello tiene un proprio elenco delle modifiche e non vedrebbe il cambiamento, e la riga di comando non chiude la porta del modello.

## MCP

`mcp_server.py` è un server MCP su stdio, senza dipendenze. Registralo nel tuo agente così:

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

Un agente collegato in questo modo può leggere i tensori, vedere quali esperti usa un testo, misurare il modello e leggere il log. Gli strumenti che modificano, anche solo per un momento, vengono rifiutati fuori dalla [gabbia](internals.md#la-gabbia).

Per collegare l'IA che già usi, [weights-mcp](https://github.com/Aero-by-AI/weights-mcp) è più facile da installare. Legge i file GGUF e questo pannello, e può modificare il modello in esecuzione se lo attivi. La modifica è stata provata solo con un pannello simulato.

| Strumenti | Per |
|---|---|
| `modelo_resumo`, `tensor_ler`, `tensor_estatisticas`, `mapa_de_camadas` | Leggere i pesi |
| `ativacao`, `atlas_de_roteamento`, `conceitos` | Vedere quali esperti lavorano su che cosa |
| `perfil_de_capacidade`, `testar_variantes`, `sinal_de_erro` | Misurare il modello |
| `diario`, `caderno`, `precedentes`, `placar` | Vedere che cosa è già stato tentato |
| `desligar_e_ver`, `pular_camada`, `reduzir_posto`, `confirmar_edicao` | Provare una modifica, solo nella gabbia |
| `painel`, `nomes` | Leggere che cosa mostra una scheda e trovare una scheda, un tensore o una route per nome. Solo quando il server gira sulla stessa macchina del pannello |
