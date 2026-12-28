[English](../../../docs/troubleshooting.md) · [中文](../../zh/docs/troubleshooting.md) · [हिन्दी](../../hi/docs/troubleshooting.md) · [Español](../../es/docs/troubleshooting.md) · [العربية](../../ar/docs/troubleshooting.md) · [Hrvatski](../../hr/docs/troubleshooting.md) · [Български](../../bg/docs/troubleshooting.md) · **Italiano** · [Deutsch](../../de/docs/troubleshooting.md)

# Risoluzione dei problemi

Torna alla [documentazione](README.md).

## Avvio e connessione

| Che cosa vedi | Perché | Che cosa fare |
|---|---|---|
| `Run with sudo.` | Leggere un altro processo richiede root | Avvialo con `sudo` |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | Non è stato trovato nessun `gufo serve` o `llama-server` in esecuzione con i pesi accessibili | Carica prima il modello. Dalla riga di comando, `--pid N` indica un processo |
| `Process N has no --model on its command line` | Il percorso del modello viene letto da lì | Avvia il motore con `--model PATH` |
| `local network only` | Il tuo indirizzo non è in `PESOS_REDES` | Aggiungi la tua rete e riavvia il server |
| `This operation is owner-only` | Sei sulla macchina del modello, o in un tunnel SSH verso di essa | Apri il pannello [da un altro computer](getting-started.md#chi-può-modificare), oppure invia la [chiave del proprietario](api.md#chi-può-chiamare-che-cosa) |
| Meno tensori del previsto subito dopo un caricamento | Il modello si stava ancora caricando | Aspetta e clicca su **Refresh** |

## Modifica

| Che cosa vedi | Perché | Che cosa fare |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | Il motore non tiene sulla GPU una copia semplice di quel tensore | Non si può modificare. Scegline un altro |
| `Type X cannot be read as numbers here yet` | Quel formato richiede il quantizzatore di llama.cpp | Imposta `PESOS_GGML` su `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | Scrivere lì potrebbe cambiare il file | Clicca su **Make editable** |
| `Part X is already edited by Y` | Quelle righe appartengono a un'altra scheda | Fai quello che dice il messaggio: di solito, disattivarla in quella scheda |
| `The model is answering another client` | Una richiesta non è finita entro 90 secondi, quindi non è stato scritto nulla | Ferma l'altro programma o riprova più tardi |
| `Could not close the model port (iptables)` | `iptables` manca o non è consentito | Installalo. Non è stato scritto nulla |
| `"X" touched more than 256 MB and keeps no undo` | L'operazione era troppo grande per conservarne una copia | Usa **Restore** |
| `This edit belongs to model X` | Le modifiche salvate sono adatte solo al modello su cui sono state fatte | Carica quel modello |
| La risposta non cambia | La modifica può essere troppo piccola, oppure il motore usa una propria copia di quel tensore | Controlla il valore in **Numbers**. Con `llama-server` sulla CPU, avvialo con `--no-repack` |

## Gli altri programmi non raggiungono il modello

La porta resta chiusa finché un peso qualsiasi differisce dal file.

1. Guarda il numero di tensori modificati nell'intestazione. Clicca su **Restore all**.
2. Se in qualche scheda c'è un interruttore attivo, disattivalo.
3. Se il server si è fermato con la porta chiusa, riavvialo e apri il pannello: la porta si apre appena i pesi coincidono con il file.
4. Se il server non parte, trova la regola con `sudo iptables -S OUTPUT | grep pesos-janela`. Ricarica prima il modello, così non resta nessuna modifica, e rimuovi quella regola.

## Il modello risponde cose senza senso

La modifica era troppo forte o in un punto delicato. **Restore all** lo rimette a posto. Se il pannello non risponde, ricarica il modello.

## Lettura di layer ed esperti

| Che cosa vedi | Perché | Che cosa fare |
|---|---|---|
| `install gdb` o `gdb could not attach to the engine` | `gdb` trova gli indirizzi, una volta per caricamento | Installalo. Verifica che non ci sia un altro debugger agganciato |
| `install a C compiler` | La spia dei layer viene compilata al primo uso | Installa `gcc` o `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse e le schede Trace conoscono solo Qwen4 su Gufo | Usa quel modello, e una build di Gufo con i suoi simboli |
| `another program keeps using the model` | Una lettura vale solo se era l'unica in corso | Ferma l'altro programma |
| `Before any edit the answer already has "X"` | Una delle tue parole giuste compare nella risposta originale | Scegli parole che solo una risposta giusta contiene |
| `The reader could not read the layers in this answer; try another question.` | Tutti i layer di una parola vanno catturati mentre il motore lavora, e questa volta non è successo | Prova un'altra domanda |
| `This tensor has not been drawn yet.` | Trace comparison disegna in background | Aspetta e guarda di nuovo |
| `No tensor is edited now` | Non c'è nulla da confrontare con l'originale | Fai prima una modifica |
| `The running model cannot stop at a layer` | Il Debugger richiede il motore con patch | Vedi [il suo README](../../../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | Avvia il motore senza MTP |

Qualcos'altro? Apri una [issue](https://github.com/Aero-by-AI/live-weights/issues) con il messaggio, la versione del motore e il nome del file del modello.
