[English](../../../docs/api.md) · [中文](../../zh/docs/api.md) · [हिन्दी](../../hi/docs/api.md) · [Español](../../es/docs/api.md) · [العربية](../../ar/docs/api.md) · **Hrvatski** · [Български](../../bg/docs/api.md) · [Italiano](../../it/docs/api.md) · [Deutsch](../../de/docs/api.md)

# HTTP API, naredbeni redak i MCP

Natrag na [dokumentaciju](README.md).

Sve što panel radi ide kroz `http://127.0.0.1:8198/api/NAME`. Parametri se šalju u query stringu ili u JSON tijelu zahtjeva, a odgovor je JSON. Pogreška dolazi kao `{"erro": "..."}` sa statusom 400, 403 ili 500.

Nazivi su na portugalskom. Oni koji vam trebaju prevedeni su u nastavku. API još nije stabilan: nazivi se mogu promijeniti.

## Tko što smije pozvati

| Pozivatelj | Smije čitati i pitati | Smije mijenjati |
|---|---|---|
| Drugo računalo u `PESOS_REDES` | Da | Da |
| Isto računalo | Da | Samo s vlasničkim ključem |
| Bilo tko drugi | Ne | Ne |

Ključ se stvara pri prvom pokretanju. Šaljite ga u zaglavlju `X-Pesos-Dono`:

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## Čitanje

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| Ruta | Parametri | Vraća |
|---|---|---|
| `estado` | | Model, engine, pronađene tenzore, što je izmijenjeno (`editados`), povijest |
| `tensores` | | Sve tenzore: naziv, vrstu, oblik, bajtove, adresu, može li se mijenjati i je li izmijenjen |
| `ler` | `t` tenzor, `linha` redak, `bloco` blok, `col` prvi stupac, `n` koliko | Vrijednosti u memoriji (`valores`) i u datoteci (`disco`), minimum, maksimum, srednju vrijednost, normu |
| `estat` | `t`, `bloco` | Statistiku bloka |
| `buscar` | `t`, `cond`, `a`, `b`, `nova` | Pretragu. `cond`: `igual` jednako, `maior` veće, `menor` manje, `entre` između, `abs_maior`, `abs_menor`, `mudou` promijenjeno, `nao_mudou`. `nova: false` filtrira zadnje pogotke |
| `perguntar` | `texto`, `max_tokens` | Odgovor modela (`resposta`) i korištene eksperte (`ativ`) |
| `diario` | `n` | Zadnje retke dnevnika |
| `edicoes` | | Spremljene izmjene |

## Mijenjanje

| Ruta | Parametri | Što radi |
|---|---|---|
| `por` | `t`, `linha`, `coluna`, `bloco`, `valor` | Postavlja jednu vrijednost |
| `op` | `t`, `op`, `v`, `alcance`, `linha`, `bloco` | Mijenja mnogo vrijednosti. `op`: `escala` množenje, `fixar` postavljanje, `somar` zbrajanje, `ruido` šum. `alcance`: `linha` redak, `bloco` blok, `tensor`, `achados` pogoci pretrage |
| `linha_vetor` | `t`, `linha`, `vetor`, `modo` | Pribraja (`somar`) ili upisuje (`fixar`) cijeli redak |
| `copiar` | `t`, `bloco_o`, `destino`, `bloco_d` | Kopira blok |
| `desfazer` | | Poništava zadnju operaciju |
| `restaurar` | `t`, ili `tudo` za sve | Kopira izvornik natrag iz datoteke |
| `restauro_referencia` | | Dvaput mjeri izvorni model na četiri stalna pitanja i sprema to kao referencu |
| `restauro_verificar` | | Ne mijenja nijednu težinu. Vraća tri odvojena rezultata: `pesos` (težine), `saida` (odgovor modela) i `estado` (spremljeno stanje panela) |
| `salvar`, `carregar`, `apagar_edicao` | `nome` | Sprema, učitava ili briše izmjenu |
| `reserva` | `quem`, `oque`, `pid`, `soltar` | Zadržava težine za skriptu koja mijenja u više zahtjeva. Otpušta se ako proces `pid` završi |

Skripta koja mjeri izmjenu i uvijek vraća težine:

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

## Rute kartica

Svaka kartica ima vlastite rute, s njezinim nazivom na početku. `*_estado` vraća stanje kartice i njezina posla i može se bez opasnosti stalno ispitivati.

| Kartica | Rute |
|---|---|
| Targeted answer edit | `answer_edit_estado`, `_criar`, `_ligar`, `_apagar`, `_perguntar`, `_bateria` |
| Steering directions | `steering_estado`, `_criar`, `_ligar`, `_apagar`, `_testar` |
| Pulse | `pulse_estado`, `_mapa`, `_iniciar`, `_parar`, `_abrir`, `_medir`, `_medidas` |
| Validation | `validation_estado`, `_salvar`, `_julgar`, `_preencher` |
| Edit presets | `presets_estado`, `_ligar`, `_medir` |
| Expert pruning | `expert_pruning_estado`, `_ligar` |
| Persistent edits | `persistent_edits_estado`, `_config`, `_agora` |
| Outlier scan | `outlier_scan_estado`, `_base`, `_varrer`, `_testar`, `_nome` |
| State map | `state_map_estado`, `_medir` |
| Tensor names | `tensor_names_estado`, `_regras`, `_rodar`, `_editar`, `_camadas`, `_partes` |
| Partial load | `partial_load_estado`, `_camadas`, `_medir`, `_gravar`, `_guardar`, `_analisar`, `_criar`, `_puxar`, `_esvaziar` i druge |
| Debugger | `debugger_estado`, `_esperar`, `_rodar`, `_paradas`, `_pausar`, `_comando` |
| Kartice Trace | `trace_estado`, `_perguntar`, `_parar`, `_modelos`, `_decidir`, `_comparar`, `_breakpoint`, `_nuvem`, `_toque` i druge |
| Agent sandbox | `agent_sandbox_*`, `grader_*`, `conhecer_*`, `caminho_*`, `sandbox_*` |

Česti glagoli: `criar` stvoriti, `ligar` uključiti ili isključiti, `apagar` izbrisati, `testar` ispitati, `medir` izmjeriti, `iniciar` pokrenuti, `parar` zaustaviti.

## Naredbeni redak

Radi bez panela, na računalu na kojem je model, kao root:

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

`--pid N`, ispred naredbe, bira proces kad radi više od jednog modela.

Ne pišite iz naredbenog retka dok panel radi. Panel vodi vlastiti popis izmjena i ne bi vidio promjenu, a naredbeni redak ne zatvara port modela.

## MCP

`mcp_server.py` je MCP poslužitelj preko stdio, bez ovisnosti. U svojem ga agentu registrirajte ovako:

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

Tako povezan agent može čitati tenzore, vidjeti koje eksperte neki tekst koristi, mjeriti model i čitati dnevnik. Alati koji mijenjaju težine, makar i na trenutak, odbijaju se izvan [kaveza](internals.md#kavez).

| Alati | Čemu služe |
|---|---|
| `modelo_resumo`, `tensor_ler`, `tensor_estatisticas`, `mapa_de_camadas` | Čitanje težina |
| `ativacao`, `atlas_de_roteamento`, `conceitos` | Koji eksperti na čemu rade |
| `perfil_de_capacidade`, `testar_variantes`, `sinal_de_erro` | Mjerenje modela |
| `diario`, `caderno`, `precedentes`, `placar` | Što je već isprobano |
| `desligar_e_ver`, `pular_camada`, `reduzir_posto`, `confirmar_edicao` | Ispitivanje izmjene, samo u kavezu |
