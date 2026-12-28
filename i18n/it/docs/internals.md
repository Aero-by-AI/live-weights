[English](../../../docs/internals.md) · [中文](../../zh/docs/internals.md) · [हिन्दी](../../hi/docs/internals.md) · [Español](../../es/docs/internals.md) · [العربية](../../ar/docs/internals.md) · [Hrvatski](../../hr/docs/internals.md) · [Български](../../bg/docs/internals.md) · **Italiano** · [Deutsch](../../de/docs/internals.md)

# Come funziona

Torna alla [documentazione](README.md).

## Trovare i pesi

1. Il server cerca un `gufo serve` o un `llama-server` in esecuzione che abbia mappata la memoria GPU o, sulla CPU, il file GGUF stesso, e legge il percorso del modello dalla sua riga di comando.
2. Legge l'intestazione del file GGUF: nome, tipo, forma e posizione di ogni tensore.
3. Confronta l'inizio di ogni blocco di memoria GPU in `/proc/PID/maps` con l'inizio di ogni tensore nel file. Una corrispondenza viene accettata solo se l'inizio, la metà e la fine sono uguali.
4. Gli indirizzi restano in `/var/tmp/pesos_vivo/PID.json` finché il modello non si ricarica.

Un tensore senza corrispondenza non si può né leggere né modificare. Succede quando il motore lo converte durante il caricamento, lo tiene sulla CPU o lo conserva insieme ad altri. Su Qwen4-35B-A3B Q8_0 con Gufo se ne trovano 648 su 882: 34.4 GB, tra cui le matrici degli esperti, dell'attenzione e dello state space.

Con `llama-server` la ricerca copre anche i tensori impacchettati dentro un blocco più grande e i modelli che girano sulla CPU direttamente dal file. In quest'ultimo caso la memoria è il file stesso, quindi le modifiche vengono rifiutate finché non clicchi su **Make editable**, che lo sostituisce con una copia privata dentro il processo.

## Cambiare un numero

I pesi sono conservati in blocchi compressi. Per cambiare un valore, il server legge il blocco, lo trasforma in numeri, applica la modifica, lo comprime di nuovo nello stesso formato e lo scrive tramite `/proc/PID/mem`. La prossima parola che il modello calcola lo usa già.

Il valore salvato può differire un po' da quello che hai chiesto, perché un blocco ha pochi bit. L'editor mostra entrambi. F32, F16, BF16 e Q8_0 vengono scritti direttamente; gli altri tipi richiedono `libggml-base.so`.

## Rimettere tutto a posto

L'originale è sempre il file GGUF. **Restore** ne ricopia i byte sulla memoria. **Undo** conserva nella memoria del server i byte precedenti a ogni operazione, quindi si perde quando il server si riavvia. Con Restore non succede.

## Tenere separate le modifiche

- **Un lavoro alla volta.** Un lavoro che scrive nei pesi, o che li usa per misurare, prende una prenotazione per tutta la sua durata. Non c'è una coda: un secondo lavoro viene rifiutato.
- **Ogni riga ha un proprietario.** Il pannello registra quale scheda ha modificato quali righe. Una scheda non può scrivere sulle righe di un'altra, e disattivarla rimette a posto solo le sue.
- **La porta del modello si chiude durante le modifiche.** La prima scrittura aggiunge una regola `iptables` che impedisce agli altri programmi locali di raggiungere la porta 8091. Prima il server aspetta fino a 90 secondi le richieste in corso; se non finiscono, non viene scritto nulla. La porta si riapre quando tutti i pesi coincidono con il file. Passano solo i processi di root, e la regola vale solo per le connessioni locali. Riguarda solo la porta 8091: se il motore è su un'altra porta, gli altri programmi possono raggiungere il modello anche durante una modifica.

## Leggere il modello mentre pensa

| Che cosa | Come | Usato da |
|---|---|---|
| Esperti scelti dal router | `gdb` trova l'indirizzo una volta per caricamento; poi la memoria viene letta durante la richiesta | Weight editor |
| Stato alla fine di ogni layer | [`engine/layer-spy`](../../../engine/layer-spy/README.md), con indirizzi trovati allo stesso modo | Pulse, Activation trace, Trace comparison |
| Fermare e cambiare lo stato | Una [patch nel motore](../../../engine/gufo-debugger/README.md) | Debugger |

I primi due mettono in pausa il motore per circa un secondo, una volta per caricamento.

## Misurare una modifica

- **Le stesse domande, prima e dopo,** a temperatura 0 e con un seed fisso.
- **Un controllo casuale:** la stessa modifica con una direzione casuale o esperti casuali. Se ottiene lo stesso effetto, la causa non era la direzione.
- **Domande tenute da parte** in Validation e in Agent sandbox. Non sono state usate per creare la modifica, e vengono eseguite una volta sola.
- **Statistica:** McNemar esatto per le risposte appaiate, Holm per i test multipli. Decide il codice, non il modello.

## La gabbia

Una sessione dell'agente gira con `systemd-run` come utente temporaneo, senza rete, senza cartella home e con un sistema in sola lettura. Un solo socket porta a un varco che inoltra le richieste al modello e un breve elenco di operazioni del pannello. Il varco conta le modifiche, richiede un'ipotesi e una previsione, e registra tutto in `/var/lib/pesos-gaiola`.

## Dove vengono conservate le cose

| Posizione | Contenuto |
|---|---|
| `/etc/pesos-vivo/pesos-dono.chave` | La chiave del proprietario, leggibile da root |
| `/var/tmp/pesos_vivo/` | Indirizzi ed elenco delle modifiche per ogni caricamento del modello |
| `diario.jsonl` | Log di modifiche e misure |
| `edicoes/` | Modifiche salvate nel Weight editor |
| `exports/` | Copie del modello fatte con **Export to the GGUF**, una cartella ciascuna |
| `trace/nuvens/`, `trace/cache/` | I disegni dei tensori e altri file che le schede Trace possono ricreare |
| Una cartella per scheda, come `answer_edit/` o `pulse/` | Quello che ha salvato quella scheda |
| `/var/lib/pesos-gaiola/` | Log delle sessioni dell'agente |

Tutte le cartelle di questo elenco che appartengono al progetto sono in `.gitignore`.
