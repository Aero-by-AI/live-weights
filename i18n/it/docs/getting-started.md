[English](../../../docs/getting-started.md) · [中文](../../zh/docs/getting-started.md) · [हिन्दी](../../hi/docs/getting-started.md) · [Español](../../es/docs/getting-started.md) · [العربية](../../ar/docs/getting-started.md) · [Hrvatski](../../hr/docs/getting-started.md) · [Български](../../bg/docs/getting-started.md) · **Italiano** · [Deutsch](../../de/docs/getting-started.md)

# Primi passi

Torna alla [documentazione](README.md).

## Che cosa ti serve

- Linux e root. Il server legge e scrive la memoria di un altro processo.
- Python 3 con `venv`.
- Un modello GGUF già caricato da [Gufo](https://github.com/gufo-org/gufo) sulla GPU, oppure da `llama-server` di [llama.cpp](https://github.com/ggml-org/llama.cpp) sulla GPU (provato con Vulkan) o sulla CPU. La maggior parte del lavoro è stata fatta con Gufo 0.42 e Qwen4-35B-A3B Q8_0; [alcuni strumenti funzionano solo lì](../README.md#limiti). Sulla CPU, avvia `llama-server` con `--no-repack`; il pulsante **Make editable** richiede `gdb`.
- `iptables` e `ss`. Il server li usa per tenere gli altri programmi lontani dal modello mentre i suoi pesi sono modificati.

Solo per alcuni strumenti:

| Strumento | Richiede anche |
|---|---|
| Modificare i K-quant (Q4_K, Q5_K...) e i formati da Q4_0 a Q5_1 | `libggml-base.so` di llama.cpp |
| Vedere quali esperti ha usato una domanda, nel Weight editor | `gdb` |
| Pulse e le due schede Trace | `gdb` e un compilatore C (`gcc` o `clang`) |
| Debugger | Gufo compilato con [questa patch](../../../engine/gufo-debugger) |
| Partial load: spostare i layer, registrare gli esperti | Gufo compilato con [questa patch](../../../engine/gufo-residency) |
| Schede Trace, Agent sandbox | `systemd` |
| Agent sandbox | Un programma agente |

## Installazione

```sh
git clone https://github.com/Aero-by-AI/live-weights
cd live-weights
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Avvio

Carica prima il tuo modello. Poi:

```sh
sudo venv/bin/python -u live_weights_server.py
```

Il pannello è sulla porta 8198. Con `llama-server`, il pannello legge la porta dalla riga di comando del motore (8080 se non è indicata). Con Gufo, l'API del modello è attesa su `127.0.0.1:8091`; se la tua è diversa, cambia `MODELO_API` in `live_weights_server.py` e `PORTA_MODELO` in `sandbox.py`.

## Chi può modificare

È la parte che coglie di sorpresa. Un browser **sulla stessa macchina del modello può guardare ma non modificare**. Lì potrebbe essere in esecuzione il modello stesso, come agente, quindi il server non dà per scontato che le richieste locali vengano da te. Anche un tunnel SSH conta come locale.

Ci sono due modi per modificare:

1. **Da un altro computer.** Autorizza la sua rete quando avvii il server, poi apri da lì `http://MACHINE:8198/`:
   ```sh
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py
   ```
   Tutti gli altri computer delle reti che indichi possono modificare, senza password. Indica solo reti di cui ti fidi, oppure un singolo indirizzo come `192.168.1.20/32`.
2. **Da uno script sulla stessa macchina,** con la chiave del proprietario. Vedi la [guida all'API](api.md#chi-può-chiamare-che-cosa).

Per impostazione predefinita può collegarsi solo la macchina stessa, quindi un'installazione nuova ti lascia dare un'occhiata e non cambia nulla.

## La tua prima modifica

1. Apri il pannello dall'altro computer. L'intestazione mostra il modello, quanti tensori si possono modificare e che cosa è modificato in questo momento.
2. In **Weight editor**, scrivi una domanda sotto **Test on the model** e inviala. Tieni a mente la risposta.
3. Scrivi `ffn_down_shexp` nel filtro e scegli un layer a metà del modello.
4. Scegli **multiply by**, `0.5`, su **whole tensor**, e clicca su **Apply**.
5. Rifai la stessa domanda. Non serve ricaricare.
6. Clicca su **Undo**, oppure **Restore this tensor**. L'intestazione dovrebbe mostrare 0 tensori modificati.

Finché un peso qualsiasi differisce dal file, gli altri programmi della macchina non possono raggiungere il modello. La porta si riapre un attimo dopo che tutto è stato ripristinato.

## Annullare, sempre

| Che cosa vuoi fare | Usa |
|---|---|
| Tornare indietro di un passo | **Undo**. Conserva le ultime 40 operazioni, fino a 256 MB ciascuna |
| Rimettere a posto un tensore | **Restore this tensor** |
| Rimettere a posto tutto | **Restore all** |
| Verificare che tutto sia tornato a posto | **Check restore**, nel Weight editor. Riporta separatamente i pesi, le risposte del modello e lo stato salvato del pannello. Per le risposte, fai clic una volta su **Save reference** prima di modificare |
| Ricominciare da capo, qualunque cosa sia successa | Ricarica il modello. Le modifiche vivono solo nella sua memoria |

Il file GGUF viene scritto solo se usi **Export to the GGUF**.

## Tenerlo in esecuzione

[`deploy/live-weights.service`](../../../deploy/live-weights.service) è un esempio di unit systemd. Adatta i percorsi e `PESOS_REDES`, copiala in `/etc/systemd/system/` e abilitala.

## Impostazioni

| Variabile | Predefinito | Significato |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Reti autorizzate ad aprire il pannello, separate da virgole |
| `PESOS_GGML` | nessuno | Percorso di `libggml-base.so`. Puoi anche metterlo in `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Istruzioni date all'agente nella sandbox |
| `PESOS_AGENTE` | `claude` nel PATH | Programma agente eseguito nella sandbox |
| `PESOS_API` | `http://127.0.0.1:8198/api/` | Dove `mcp_server.py` trova il pannello |
| `PESOS_EXPORTS` | `exports/` | Dove vanno le copie esportate del modello |
| `LIVE_WEIGHTS_URL` | nessuno | Indirizzo del motore, quando il pannello non riesce a raggiungerlo sulla sua porta (un container, un'altra macchina). Se il processo del motore non è su questa macchina, puoi fare domande ma non modificare |
| `LIVE_WEIGHTS_START` | nessuno | Comando che avvia il modello, per esempio `systemctl start my-model`. **Prepare for editing** lo esegue quando il modello è spento. Senza, avvii tu il modello |
| `LIVE_WEIGHTS_MODEL` | nessuno | Nome del modello da inviare al motore, al posto di quello che dichiara |
| `LIVE_WEIGHTS_API_KEY` | nessuno | Chiave API del motore, se la richiede |
| `HF_TOKEN` | nessuno | Token di Hugging Face, per i modelli ad accesso limitato in **Fine-tune changes**. Viene inviato solo a huggingface.co |

Prossima lettura: [che cosa fa ogni scheda](tabs.md).
