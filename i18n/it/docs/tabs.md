[English](../../../docs/tabs.md) · [中文](../../zh/docs/tabs.md) · [हिन्दी](../../hi/docs/tabs.md) · [Español](../../es/docs/tabs.md) · [العربية](../../ar/docs/tabs.md) · [Hrvatski](../../hr/docs/tabs.md) · [Български](../../bg/docs/tabs.md) · **Italiano** · [Deutsch](../../de/docs/tabs.md)

# Le schede

Torna alla [documentazione](README.md). Per poter modificare, leggi prima [chi può modificare](getting-started.md#chi-può-modificare).

In tutto il pannello, un solo lavoro alla volta può usare i pesi. Se ce n'è già uno in corso, il rifiuto dice quale e da quando.

| Scheda | Cambia i pesi? | Resta attiva alla fine? |
|---|---|---|
| [Weight editor](#weight-editor) | Sì | Sì, finché non annulli |
| [Targeted answer edit](#targeted-answer-edit) | Sì | Finché l'interruttore è attivo |
| [Steering directions](#steering-directions) | Sì | Finché l'interruttore è attivo |
| [Expert pruning](#expert-pruning) | Sì | Finché l'interruttore è attivo |
| [Edit presets](#edit-presets) | Sì | Finché l'interruttore è attivo |
| [Persistent edits](#persistent-edits) | Dopo un ricaricamento | Sì |
| [Pulse](#pulse) | Durante la ricerca | No |
| [Validation](#validation) | Mentre giudica | No |
| [Outlier scan](#outlier-scan) | Mentre prova | No |
| [State map](#state-map) | Mentre misura | No |
| [Tensor names](#tensor-names) | Mentre misura | No |
| [Partial load](#partial-load) | Riempie o svuota uno scheletro | Sì |
| [Debugger](#debugger) | No, cambia lo stato di una sola risposta | No |
| [Activation trace](#activation-trace) | Solo quando confronta una modifica con l'originale | La tua modifica viene rimessa |
| [Trace comparison](#trace-comparison) | No | No |
| [Agent sandbox](#agent-sandbox) | Mentre prova | No |

Non tutte le schede sono già state eseguite su Qwen4: Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load e Agent sandbox sono state costruite e misurate su un modello precedente. Vedi [Limiti](../README.md#limiti).

Alcune domande integrate sono in portoghese, perché le misure dipendono dalla loro formulazione esatta. Puoi scrivere le tue in qualsiasi lingua.

## Weight editor

L'editor dei pesi: vedi e cambi i numeri di qualsiasi tensore raggiungibile dal pannello.

1. Filtra l'elenco per nome e scegli un tensore. **Image** mostra la matrice intera, **Numbers** mostra una riga.
2. Scegli un'operazione (moltiplica per, imposta a, somma, rumore) e dove: la riga, il blocco, il tensore intero o i risultati della ricerca.
3. **Apply**, poi fai una domanda sotto **Test on the model**.

Qui trovi anche:

- **Search:** trova i valori per grandezza o intervallo, e restringi con **Next search**. **Changed** trova ciò che differisce dal file.
- **Turn off this expert** (spegni questo esperto) e **Copy another one here** (copiane un altro qui), nei tensori degli esperti.
- **Activation of the last question:** gli esperti usati dalla domanda, una riga per layer.
- **Concepts:** fornisci frasi su un argomento e frasi su altre cose. Trova gli esperti usati solo dall'argomento e ti permette di scalarli.
- **Save current edit:** conserva la differenza dal file, da caricare in seguito. Una modifica si carica solo sul modello su cui è stata fatta.

## Targeted answer edit

Modifica mirata di una risposta: fai dare al modello un'altra risposta a una domanda.

1. Scrivi la domanda e la nuova risposta, e clicca su **Swap** (sostituisci). Funziona meglio con risposte di una sola parola e richiede circa un minuto e mezzo per ogni pezzo della nuova parola.
2. Usa l'interruttore **On** per attivarla o disattivarla.
3. **Ask** confronta qualsiasi domanda con e senza le sostituzioni.
4. Il set di controllo mostra quali altre risposte si sono spostate.

La scheda modifica righe della matrice di uscita. Vedi l'[esempio svolto](../../../examples/answer-swap/README.md).

## Steering directions

Direzioni di steering: spingi una parola solo in un certo tipo di situazione, per esempio "quando viene chiesta una risposta in inglese".

1. Dai un nome all'area. Scrivi la frase che porta una domanda al suo interno e quella che la lascia fuori.
2. Indica la parola da spingere. Deve essere un singolo token.
3. Fornisci almeno 4 domande; 8 vanno bene. Ognuna richiede circa 3 minuti di misura.
4. Clicca su **Map area**, poi usa il suo interruttore e provala con domande nuove.

Le sostituzioni e le aree non possono essere attive insieme.

## Pulse

L'impulso: trova la modifica più piccola che porta il modello a una risposta data, e guarda la ricerca.

1. **Question** e **Right answer** (domanda e risposta giusta). Comincia con le parole che il modello usa oggi e cambia solo dove sbaglia.
2. **Right when it says** e **Wrong when it says** (giusta o sbagliata quando dice): poche parole, separate da virgole. Ne basta una. Senza, niente verifica la risposta scritta.
3. **Also check** (controlla anche): fino a 14 domande, una per riga, che non devono rompersi. Dopo `|` vanno le parole di una risposta giusta, e dopo un altro `|` le parole di una sbagliata:
   ```
   What is the capital of Australia? | Canberra | Sydney
   ```
4. **Walk** legge soltanto. Mostra la probabilità di ogni parola e dove il modello lascia il percorso.
5. **Pulse** cerca, confronta il risultato con controlli casuali e rimette a posto i pesi.

Il risultato viene salvato come caso. **Start from** comincia una nuova ricerca sopra un caso salvato. Come scegliere una buona domanda è spiegato nelle [16 regole](minimal-edit-rules.md).

Solo Qwen4 su Gufo.

## Validation

Validazione: una modifica viene giudicata da qualcuno che non è il suo autore, cioè da semplice codice.

1. Scegli una sostituzione o un'area.
2. Compila tre elenchi: domande che devono cambiare, domande simili che non devono, e domande generali che non devono.
3. Imposta i limiti. Per impostazione predefinita deve cambiare almeno il 90% dei bersagli e può cambiare al massimo il 5% di ciascuno degli altri elenchi.
4. Clicca su **Judge**.

Tre domande su 10 vengono tenute da parte. Vengono eseguite solo se le altre passano, e una volta sola. Per giudicare di nuovo, scrivine di nuove.

## Edit presets

Modifiche pronte: modifiche pubblicate, applicate con un clic, ognuna misurata rispetto all'originale e a una direzione casuale.

L'unico preset incluso è stato fatto per un modello precedente con 48 layer. Modifica i layer 44 e 45, quindi non è adatto a Qwen4-35B-A3B, che ne ha 40. Aggiungi i tuoi a `RECEITAS` in `tabs.py`.

## Expert pruning

Potatura degli esperti: spegni parti intere del modello e tieni il taglio solo finché i calcoli restano giusti.

Non è incluso alcun profilo. [`experiments/pruning_search.py`](../../../experiments/pruning_search.py) li cerca sul tuo modello e scrive `experiments/corte2.json`, che la scheda legge. Richiede la chiave del proprietario e gira a lungo.

## Persistent edits

Modifiche persistenti. Le modifiche spariscono quando il modello si ricarica. Qui spunta sostituzioni, aree, preset o un profilo di potatura, attiva la scheda, e il pannello li riapplica dopo ogni caricamento. Disattivata per impostazione predefinita. Le modifiche fatte a mano nel Weight editor non sono nell'elenco: quelle vanno salvate e caricate.

## Outlier scan

Ricerca di outlier: cerca le matrici che vale la pena modificare.

1. **Measure the intact model** misura il modello intatto sulle domande, così sai dove sbaglia.
2. **Scan the weights** scandisce i pesi. Legge il file, non il modello, e segnala le matrici in cui una direzione spicca sulle altre.
3. **Test** prova un candidato. Rimuove quella direzione e confronta con una casuale.
4. Dagli un nome in base all'effetto misurato.

Scrivi le tue domande nella forma `[group] question => correct number`.

## State map

Mappa degli stati: ogni domanda misurata è un punto. Punti vicini hanno lasciato il modello in stati simili. Clicca su un punto per vedere i suoi vicini o per sostituirne la risposta. Si riempie man mano che usi Targeted answer edit e Steering directions.

## Tensor names

Nomi dei tensori: dà a ogni tipo di tensore un nome leggibile, in base a ciò che si rompe quando viene azzerato. **Measure and name by the rules** usa regole fisse; **Let the model name the missing ones** chiede al modello di dare i nomi che mancano. Un nome scritto da te non viene mai sostituito. Durante l'esecuzione gli altri programmi non hanno accesso al modello.

## Partial load

Caricamento parziale: scegli quanta parte del modello resta in VRAM, vedi quali esperti usa, oppure parti da una copia quasi vuota e carichi solo alcuni pesi. Ha [una guida a parte](partial-load.md).

## Debugger

Il debugger: ferma il modello a un layer, nel mezzo di una parola.

1. Scrivi una domanda e clicca sui layer in cui deve fermarsi. Puoi aggiungerne o toglierne durante la risposta.
2. **Run.** Quando si ferma, compare lo stato di quel layer.
3. Moltiplicalo, azzeralo, cambia un valore, oppure copialo da un punto di arresto e incollalo in un altro. **Undo** riporta l'originale.
4. **Next layer** ne esegue uno in più. **Continue** prosegue fino al prossimo punto di arresto.

Alla fine vedi la risposta con gli arresti accanto a quella senza. Richiede un [motore con patch](../../../engine/gufo-debugger/README.md), senza MTP.

## Activation trace

Traccia delle attivazioni: fai una domanda e segui ogni parola attraverso i layer.

1. Scrivi la domanda e clicca su **Ask**. Ogni parola diventa una linea, dal primo layer all'ultimo, mentre il modello risponde.
2. Clicca su una parola e muovi il cursore dei layer, oppure premi ▶. Vedi che cosa direbbe il modello se si fermasse a quel layer, quando compare la parola finale e quali esperti ha usato.
3. **See what decided** (vedi che cosa ha deciso) misura che cosa ha aggiunto ogni layer a una parola.
4. Con una modifica attiva, **Compare with the original** mostra quali layer ha cambiato, e **Run until the change** si ferma alla prima parola e al primo layer in cui gli esperti differiscono. Entrambi tolgono la modifica per un momento e poi la rimettono.

Solo Qwen4 su Gufo. Richiede `gdb`, un compilatore C e `systemd`. Ogni passo viene ripetuto finché tutti i layer non sono stati catturati, quindi è più lento di una risposta normale. I pulsanti dei passi 3 e 4 superano i loro test su un modello simulato, ma questa copia non li ha eseguiti su quello reale.

## Trace comparison

Confronto delle tracce: le stesse parole, disegnate sui tensori. Ogni nuvola è un tensore in un layer e ogni punto è una riga, oppure un esperto se scegli il router.

1. Scegli un tipo di tensore. La prima volta, le nuvole vengono disegnate in background a partire dal file GGUF.
2. Fai una domanda con **Ask**. La linea mostra il percorso di una parola da un layer all'altro, e i punti gialli sono le righe che accende di più.
3. **Open in the editor** porta a quel tensore.

## Agent sandbox

Sandbox per agenti: lascia che un modello proponga modifiche a se stesso, mentre semplice codice misura e decide.

1. **Calibrate** trova, per ogni compito, il livello a cui il modello ne azzecca circa la metà. **Measure the original** stabilisce la baseline.
2. **Prepare sealed set** (prepara il set sigillato) e **Run controls** (esegui i controlli). Le domande sigillate non vengono mai mostrate all'agente.
3. **Start conversation** apre una sessione nella gabbia, con un limite di tempo. L'agente non ha rete né accesso ai tuoi file, solo un varco verso il modello e i pesi.
4. Ogni modifica richiede prima un'ipotesi e una previsione. Il codice la applica, la misura, rimette a posto i pesi e dà un punteggio alla previsione.
5. **Confirm on sealed set** dà il verdetto finale su una modifica.

Puoi anche provare una modifica tua con **Triage**, o avviare la ricerca alla cieca. **Try to break out of the cage** (prova a evadere dalla gabbia) verifica l'isolamento sulla tua macchina. Nessuna modifica ha ancora superato il test sigillato.
