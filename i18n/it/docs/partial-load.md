[English](../../../docs/partial-load.md) · [中文](../../zh/docs/partial-load.md) · [हिन्दी](../../hi/docs/partial-load.md) · [Español](../../es/docs/partial-load.md) · [العربية](../../ar/docs/partial-load.md) · [Hrvatski](../../hr/docs/partial-load.md) · [Български](../../bg/docs/partial-load.md) · **Italiano** · [Deutsch](../../de/docs/partial-load.md)

# Caricamento parziale

Come usare la scheda **Partial load**. Torna al [README](../README.md).

La scheda ha tre blocchi. I primi due richiedono un motore con patch per le funzioni principali; il terzo, **Skeleton** (scheletro), no. Uno scheletro è un GGUF sparso.

> [!NOTE]
> La patch esiste solo per Gufo 0.37.0 con Qwen3.8-Flash-Next, il modello su cui è stata costruita questa scheda. Non abbiamo ancora usato la scheda con Qwen4.

Che cosa è stato eseguito su un motore reale, su una sola macchina: il blocco VRAM and RAM (otto layer spostati fuori hanno liberato 12.8 GiB di VRAM, con lo stesso testo in ogni misura), la registrazione e l'analisi dell'uso degli esperti (comprese due conversazioni contemporanee) e la creazione di uno scheletro, risultato identico a quello di una precedente esecuzione autonoma in cui caricare tutti i layer dava le risposte del modello completo. Il caricamento e lo svuotamento tramite la scheda finora sono stati eseguiti solo nei test, con un motore finto.

**VRAM and RAM** (VRAM e RAM). Imposta **Layers in VRAM** e clicca su **Apply**: gli ultimi layer passano nella RAM, o tornano indietro, mentre il modello resta caricato. **Measure** genera 200 token con una domanda fissa e aggiunge una riga a una tabella con VRAM, RAM libera, velocità e se il testo è uguale a quello della prima riga per quel modello. Measure funziona con qualsiasi motore raggiungibile dal pannello; per spostare i layer serve Gufo 0.37.0 compilato con la patch in [`engine/gufo-residency`](../../../engine/gufo-residency) e avviato con `GUFO_RESIDENCY_DIR`. La scheda ricava quella cartella dal processo in esecuzione, quindi non c'è nulla da configurare. `GUFO_RESIDENCY_MOVABLE` stabilisce quanti degli ultimi layer si possono spostare. Il pannello non vede i pesi dei layer spostabili: la scheda dice quanti sono, e le altre schede non possono leggerli né modificarli finché il controllo è attivo.

Se vuoi un pulsante **Turn on** / **Turn off** per il controllo della memoria, crea `partial_load/motor.json` con i tuoi comandi per riavviare il motore con e senza di esso:

```json
{
  "ligar": ["systemctl", "restart", "my-engine-residency"],
  "desligar": ["systemctl", "restart", "my-engine"],
  "aviso": "The model reloads and stops answering for a while."
}
```

`ligar` attiva, `desligar` disattiva e `aviso` è il testo mostrato prima della conferma. Ogni comando è un elenco di argomenti, viene eseguito come root senza shell e deve terminare appena il riavvio è partito. Il file è facoltativo.

**Expert use** (uso degli esperti). Mostra se pochi esperti fanno la maggior parte del lavoro in quello che chiedi al modello. La registrazione richiede lo stesso motore con patch.

1. Clicca su **Record**, usa il modello come fai di solito, poi **Stop**. Per registrare soltanto, avvia il motore con `GUFO_RESIDENCY_MOVABLE=0`.
2. Dai un nome alla registrazione e clicca su **Save**. Finisce in `partial_load/rastros/` e viene analizzata subito. **Analyze** ripete l'analisi con altre dimensioni della cache, e funziona anche senza il motore con patch.
3. Leggi i numeri in base alla loro etichetta:
   - **measured** (misurato): quanta parte del lavoro fanno gli esperti più usati di ogni layer, quanti esperti diversi ha usato ogni layer, e gli stessi dati per richiesta. "Chosen beforehand" (scelti in anticipo) sceglie gli esperti sulla prima metà delle richieste e li verifica sulla seconda.
   - **estimated** (stimato): una simulazione che tiene in memoria solo N esperti per layer e legge gli altri dal disco. Fornisce i miss per token, la VRAM liberata e il tempo di lettura per token. In realtà non viene spostato nulla. Per il tempo di lettura, compila **Disk read per expert** o clicca su **Measure the disk**.

**Skeleton (sparse GGUF)** (scheletro, GGUF sparso). Una copia del GGUF con i grandi tensori quantizzati lasciati vuoti: stessa dimensione apparente, pochissimo disco. Il motore la carica in fretta, e ogni tensore vuoto vale zero finché non ne carichi i pesi.

1. Con il modello intero in esecuzione, apri **Create a skeleton** e clicca su **Find the ones the engine converts**. Alcuni motori convertono certi tensori durante il caricamento, quindi i byte grezzi non arrivano mai sulla GPU e riempirli dopo non avrebbe effetto. Questi vanno nell'elenco **Stay real** (restano reali) e vengono copiati per intero.
2. Compila **Real model** e **Destination folder** e clicca su **Create skeleton**. Questa operazione legge e scrive soltanto su disco. I tensori quantizzati da 1 MB in su vengono lasciati vuoti; puoi cambiare il limite. Lascia il modello reale dov'è: il caricamento dei pesi e il ripristino leggono da lì.
3. Avvia il motore con il suo comando abituale, indicando il file dello scheletro invece del modello. Il pannello non lo fa al posto tuo. Se è in esecuzione più di un motore, scegli questo nel selettore dei processi del **Weight editor**.
4. Clicca su **Pull everything**, oppure scegli i layer e un tipo di tensore e clicca su **Pull** (carica). **Empty** (svuota) fa l'inverso. La griglia mostra quali parti sono piene. Caricare o svuotare una parte che avevi modificato scarta la modifica, e la scheda prima ti chiede conferma.

Limiti:

- Svuotare una parte spegne quello che fa. Non libera VRAM: il motore riserva tutto lo spazio quando si carica.
- Un tensore che il motore legge dal file su richiesta viene riempito nel file stesso dello scheletro, quindi occupa spazio su disco e resta pieno dopo un ricaricamento. Tutto ciò che è stato caricato sulla GPU torna vuoto quando il motore si ricarica.
- Se ricrei uno scheletro mentre un motore lo sta usando, riavvia quel motore prima di caricare i pesi.
