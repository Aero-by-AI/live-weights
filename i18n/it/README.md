[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · **Italiano** · [Deutsch](../de/README.md)

<p align="center"><img src="../../docs/banner.svg" alt="live-weights: modifica i pesi di un LLM mentre è in esecuzione" width="100%"></p>

<p align="center">
<img alt="stato: sperimentale" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="piattaforma: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="formato: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="nessun addestramento" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="dona con PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chatta su Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**live-weights** ti permette di cambiare i pesi di un LLM locale mentre è in esecuzione. Fai una domanda, cambia un numero, rifai la domanda, annulla. Niente ricaricamento, niente addestramento, e il file del modello su disco cambia solo se vi esporti una modifica. Oggi funziona con Qwen4-35B-A3B, un modello mixture-of-experts da 35B, su una sola macchina AMD. L'editor dei pesi funziona con due motori: **Gufo** e **llama.cpp** (`llama-server`).

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="Il pannello con l'editor dei pesi aperto su Qwen4" width="100%"></p>
<p align="center"><sub>Il pannello su Qwen4. A sinistra: tutti gli strumenti, raggruppati per fase del lavoro. Al centro: i tensori e i numeri di uno di essi, pronti da modificare. A destra: interroga il modello e confronta il prima e il dopo.</sub></p>

<p align="center"><img src="../../docs/architecture.svg" alt="Architettura: il browser, una IA via MCP e l’agente nella sandbox arrivano al server, che interroga il modello in esecuzione e scrive i pesi nella sua memoria; ogni ripristino viene dal file GGUF" width="100%"></p>

[Che cosa puoi fare](#che-cosa-puoi-fare) · [Debugger](#debugger) · [Pulse](#pulse) · [Segui una parola](#segui-una-parola-che-attraversa-il-modello) · [Il modello ha modificato se stesso](#il-modello-ha-modificato-se-stesso) · [Avvio rapido](#avvio-rapido) · [A che punto siamo](#a-che-punto-siamo) · [Risultati](#risultati-tecnici)

> [!WARNING]
> Il server gira come **root** e scrive nella memoria di un altro processo. Una scrittura sbagliata può compromettere il modello caricato finché non lo ripristini o lo ricarichi. Tieni la porta dentro una rete di cui ti fidi.

<a id="about-the-method"></a>

## Sul metodo: sperimentazione esplorativa

Gli studi e le prove di questo repository sono fatti per *sperimentazione esplorativa*: partono da un concetto iniziale, non dalla teoria già pronta, e seguono ciò che gli esperimenti mostrano. Non si può arrivare in un posto completamente nuovo con un manuale che dice già com'è la strada e come funziona.

Per questo troverai nomi fantasiosi e analogie in mezzo a parti scientifiche, a volte per cose che hanno già un nome tecnico. Qui, per esempio, uno *skeleton* (scheletro) è un GGUF sparso, la *cage* (gabbia) è una sandbox e i *layer twins* (gemelli di layer) sono expert di layer diversi che si corrispondono. Il nome mostra come è stata esplorata l'idea. A sostenere ogni risultato sono le misure, i controlli e i limiti scritti accanto.

## Perché

Provare un'idea sui pesi di un modello di solito vuol dire modificare il checkpoint, convertirlo, quantizzarlo e ricaricarlo. Qui il modello resta caricato e cambi i numeri dove già si trovano.

- **Veloce:** rifai la domanda subito dopo la modifica, senza ricaricare.
- **Reversibile:** puoi ripristinare qualsiasi tensore, o tutti, dal file su disco. **Check restore** confronta i pesi con quel file.
- **Onesto sulla quantizzazione:** ogni scrittura viene salvata nel formato del tensore (Q4_K, Q5_1, Q8_0...), e l'editor mostra quanto il valore salvato è lontano da quello che hai chiesto.
- **Pronto da conservare:** **Export to the GGUF** scrive solo i tensori modificati in una copia del modello, o nel file stesso. Senza conversione e senza una nuova quantizzazione.

## Che cosa puoi fare

Il pannello ha 48 strumenti, nell'ordine del lavoro. La domanda che scrivi in alto è condivisa tra tutti. [Le schede](docs/tabs.md) li spiega uno per uno.

| Fase | A che cosa serve | Strumenti |
|---|---|---|
| **Domanda (Ask)** | Seguire una risposta attraverso i layer: la probabilità di ogni parola, gli esperti che ha usato, che cosa guarda ogni testa di attenzione, quali layer hanno deciso | Activation trace, Answer grid, Expert board, Word circuit, Attention heads, Layer translator, Creativity, Make a circuit, Trace comparison |
| **Regione (Region)** | Trovare in quale punto del modello spicca un argomento o una misura | Subjects, State map, Layer tracks, Twin layers |
| **Parte (Part)** | Leggere e modificare i numeri di un tensore, vedere i pesi come forme, scandire tutti gli esperti, leggere che cosa dice il file | Weight editor, Outlier scan, Weight shapes, MoE scanner, Trail map, Tensor names, Part cards, Model manual, Model inspection, 3D architecture, Fine-tune changes, Tensor map, Word set, Extra input (PLE), Coordinates and words, Words and experts |
| **Modifica (Edit)** | Passare da una risposta sbagliata a una modifica piccola e provata, sostituire una risposta, fare steering, potare, copiare tensori da un file buono | Fix an answer, Compare and repair, Targeted answer edit, Steering directions, Expert pruning, Edit presets, Pulse |
| **Approvazione (Approve)** | Misurare una modifica: se ha un effetto, che intensità dovrebbe avere, che cosa la sostiene, se supera le domande tenute da parte | Validation, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer |
| **Conservazione (Keep)** | Rimettere le modifiche scelte quando il modello si ricarica, e vedere ogni scrittura in ordine | Persistent edits, Timeline |
| **Laboratorio (Lab)** | Fermare il modello nel mezzo di una parola, caricarne solo una parte, danneggiarlo di proposito, lasciarlo lavorare sui propri pesi | Partial load, Agent sandbox, Debugger, Damage map |

Quello che scandisci viene salvato e compare nei disegni: i risultati di Trail map, Twin layers e MoE scanner diventano tracce in **Layer tracks** e colori in **Weight shapes**.

<p align="center"><img src="../../docs/layer-tracks-qwen4.png" alt="Layer tracks su Qwen4: una traccia per ogni misura, lungo i 40 layer" width="100%"></p>
<p align="center"><sub>Layer tracks: le misure salvate di Qwen4, una traccia ciascuna, lungo i suoi 40 layer.</sub></p>

Agent sandbox fa di questo progetto un banco di prova per l'**auto-miglioramento ricorsivo**. Il modello propone una modifica a se stesso e prevede il risultato; la modifica viene applicata, misurata e conservata per il tentativo successivo. È semplice codice a decidere se qualcosa è migliorato. Il modello non si dà mai il voto da solo.

## Debugger

Sono breakpoint per un modello linguistico. Il Debugger si aggancia dall'esterno a un motore già in esecuzione, come gdb, e lavora sulla risposta mentre viene calcolata:

- **Fermati** dopo un layer qualsiasi, nel mezzo di una parola, con il forward pass non ancora concluso.
- **Leggi e cambia** lo stato a quel layer: moltiplicalo, cambia singoli valori, copialo in un altro punto di arresto, annulla.
- **Avanza** di un layer, oppure **continua** dallo stesso punto. Il forward pass sospeso prosegue; non viene rieseguito.
- **Confronta** con la stessa domanda eseguita senza fermarsi. Se non cambi nulla, le due risposte devono essere uguali.

Per quanto ne sappiamo, è il primo che ferma un forward pass, ti lascia cambiare lo stato, avanza di un layer e riprende, tutto dall'esterno: abbiamo esaminato 16 tra debugger e strumenti simili e non ne abbiamo trovato nessuno che faccia tutte e quattro le cose.

Gufo va compilato con la patch in [`engine/gufo-debugger`](../../engine/gufo-debugger). Su Qwen4-35B-A3B ridotto a 4 layer, fermarsi e ripartire ha dato una risposta identica bit per bit. Il modello completo, fermato al layer 20, ha fatto lo stesso in 300 testi su 300. Gli altri test sono stati fatti solo sul modello ridotto. Il [README della patch](../../engine/gufo-debugger/README.md#what-we-tested) riporta tutti i risultati.

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="La scheda Pulse su Qwen4: due risposte attraversano i 40 layer, poi i layer vengono scanditi e modificati uno per uno" width="100%"></p>
<p align="center"><sub>Replay di un'esecuzione registrata su Qwen4, accelerato e abbreviato. Ogni linea è una parola che attraversa i 40 layer. Questa esecuzione è finita senza nessuna modifica approvata: nessuna parte ha dato in modo stabile la risposta giusta.</sub></p>

Tu scrivi una domanda e la risposta giusta. Pulse trova il punto in cui il modello si allontana da quella risposta e cerca la modifica più piccola che ve lo riporta:

- **Walk:** il modello percorre parola per parola la risposta giusta, poi la propria. Questa parte legge soltanto.
- **Pulse:** scandisce i layer, parte da dove intervenire aiuta di più e in ognuno tiene solo ciò che batte un controllo casuale.
- **Decisione:** cerca la parte più piccola la cui risposta scritta è giusta, anche con l'intensità aumentata o ridotta del 10%, e la confronta con 10 perturbazioni casuali.
- **Restituzione:** i pesi tornano all'originale e il risultato viene salvato come caso che puoi riaprire.

Servono Gufo con Qwen4-35B-A3B, `gdb` e un compilatore C. Il motore non ha bisogno di patch. Vedi [che cosa abbiamo provato](../../engine/layer-spy/README.md#what-we-tested).

## Segui una parola che attraversa il modello

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Una parola di una risposta dal vivo seguita attraverso i 40 layer di Qwen4" width="100%"></p>

Una parola di una risposta dal vivo, nella scheda **Trace comparison**. Ogni nuvola è lo stesso tensore in un layer, i punti gialli sono le righe che la parola accende di più e la linea è il suo percorso da un layer all'altro.

## Il modello ha modificato se stesso

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 ha modificato quattro dei propri layer mentre era in esecuzione: prima non indica il numero di morti della Grande carestia cinese, dopo sì" width="100%"></p>

Abbiamo dato a Qwen4 [16 regole scritte](docs/minimal-edit-rules.md) e gli strumenti di questo pannello, e lo abbiamo lasciato lavorare sui propri pesi. Ha scelto la domanda, ha scandito i suoi 40 layer e ha deciso per una modifica ai layer dal 20 al 23. Uno script si è limitato a eseguire ogni passo e a registrarlo.

- **Prima e dopo:** alla domanda, con il ragionamento disattivato, su quante persone morirono nella Grande carestia cinese, l'originale non dà alcun numero. Il modello modificato risponde che le fonti ufficiali cinesi citano "da 15 a 20 milioni di morti in eccesso".
- **Rispetto ai controlli:** su 12 formulazioni della domanda, la sua modifica ha dato un numero di morti in 6, le direzioni ricavate da domande non correlate in 2 risposte su 120, quelle casuali in 3 su 60 e il modello originale in nessuna.
- **Non aggiunge un fatto mancante:** con il ragionamento attivo, l'originale dà già il numero di morti in tutte le 12 formulazioni.
- **Nessun costo visibile in matematica:** con il ragionamento attivo, sia il modello originale sia quello modificato risolvono 130 dei 134 problemi più difficili di MATH-500. Una perdita di meno di circa 6 problemi non si vedrebbe.
- **Ha peggiorato alcune risposte:** di altre 12 domande su argomenti censurati, due hanno raccontato di più, due hanno dato più dettagli ma con errori nuovi e due sono peggiorate. Anche la cifra cambia con l'intensità della modifica.

È un caso solo, non un benchmark. Lo script, i log completi, i test successivi e l'esecuzione precedente che non ha superato il controllo casuale sono in [`examples/self-edit`](../../examples/self-edit).

## Avvio rapido

Ti servono Linux, root, Python 3 e un modello GGUF già in esecuzione su **Gufo** o su **llama.cpp** (`llama-server`). Il pannello trova da solo il motore in esecuzione. Finora la maggior parte del lavoro è stata fatta su Gufo; in [Limiti](#limiti) c'è scritto quali strumenti lo richiedono. Nessuno ha ancora eseguito questi passi partendo da un clone pulito, quindi aspettati di doverli adattare.

1. Installa:
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. Avvia il server. Si può modificare da un browser su **un altro computer**, quindi autorizza la sua rete in `PESOS_REDES`. Indica solo reti di cui ti fidi: non c'è password. Per modificare tensori K-quant come Q4_K, fai puntare `PESOS_GGML` a `libggml-base.so` di llama.cpp:
   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. Da quel computer apri `http://MACHINE:8198/`, vai su **Weight editor**, scegli un tensore, cambia un valore e fai una domanda. **Restore this tensor** annulla la modifica. Sulla macchina del modello il pannello mostra tutto ma rifiuta le modifiche.

Le schede **Pulse** e **Trace** richiedono anche `gdb` e un compilatore C (`gcc` o `clang`). La prima volta che una di loro legge un modello appena caricato, mette in pausa il motore per circa un secondo.

Con `llama-server`, il pannello legge la porta dalla riga di comando del motore (8080 se non è indicata). Con Gufo, l'API del modello è attesa su `127.0.0.1:8091`; se la tua è diversa, cambia `MODELO_API` in `live_weights_server.py` e `PORTA_MODELO` in `sandbox.py`.

<details>
<summary><b>Riga di comando, senza il pannello</b></summary>

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```
</details>

<details>
<summary><b>Lasciare che il modello modifichi se stesso, o collegare un agente</b></summary>

- **Dentro la sandbox:** apri la scheda **Agent sandbox**, calibra i compiti, prepara il set sigillato, esegui i controlli e avvia una conversazione. Sullo schermo la sandbox si chiama *cage* (gabbia). Usa `systemd-run`, `iptables` e una CLI per agenti che parla con il modello locale.
- **Fuori dalla sandbox:** registra `mcp_server.py` come server MCP stdio. Lì un agente può solo leggere e misurare; le modifiche vengono rifiutate.
</details>

<details>
<summary><b>Configurazione</b></summary>

| Variabile | Predefinito | Significato |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Reti autorizzate a raggiungere il pannello, separate da virgole |
| `PESOS_GGML` | (nessuno) | Percorso di `libggml-base.so`; puoi anche metterlo in `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | File della skill copiato nella sandbox |
| `PESOS_AGENTE` | `claude` nel PATH | Programma agente eseguito dentro la sandbox |
| `PESOS_MODELS` | `~/models` | Cartelle con i tuoi file GGUF, separate da `:` |
| `LIVE_WEIGHTS_URL` | (nessuno) | Indirizzo del motore, quando il pannello non riesce a raggiungerlo sulla sua porta (un container, un'altra macchina). Se il processo del motore non è su questa macchina, puoi fare domande ma non modificare |
| `LIVE_WEIGHTS_START` | (nessuno) | Comando che avvia il modello, per esempio `systemctl start my-model`. **Prepare for editing** lo esegue quando il modello è spento. Senza, avvii tu il modello |
| `LIVE_WEIGHTS_MODEL` | (nessuno) | Nome del modello da inviare al motore, al posto di quello che dichiara |
| `LIVE_WEIGHTS_API_KEY` | (nessuno) | Chiave API del motore, se la richiede |
| `PESOS_ENGINE_SOURCES` | (nessuno) | Cartelle con i sorgenti dei motori, separate da `:`. Part cards vi cerca la riga che usa un tensore |
| `PESOS_FEELINGS` | `circuit_maker/states` | Cartella con gli stati catturati da cui Make a circuit costruisce le sue direzioni. Non sono nel repository |
| `PESOS_CAPTURE_ENGINE`, `PESOS_CAPTURE_MODEL` e altre | (nessuno) | Il motore di cattura: vedi [il suo README](../../engine/gufo-capture/README.md#tell-the-panel-where-it-is) |

Al primo avvio il server crea una chiave del proprietario in `/etc/pesos-vivo/pesos-dono.chave`, leggibile solo da root. Le route che lasciano attiva una modifica la richiedono. [`deploy/live-weights.service`](../../deploy/live-weights.service) è un esempio di unit systemd.
</details>

## Come funziona

<p align="center"><img src="../../docs/how-it-works.svg" alt="Schema: il modello in esecuzione, il server live-weights, il pannello, il file GGUF, la sandbox e il valutatore" width="100%"></p>

1. Il server trova il processo del modello e abbina i tensori del file GGUF ai loro indirizzi nella memoria della GPU.
2. Legge e scrive a quegli indirizzi tramite `/proc/<pid>/mem`, mentre il modello continua a rispondere.
3. Per annullare, ricopia i byte originali dal file.

Che cosa fa ogni file: [`docs/files.md`](docs/files.md).

## A che punto siamo

- **Un modello, una macchina.** Lavoriamo su Qwen4-35B-A3B (Q8_0) con Gufo 0.42. L'editor raggiunge 648 dei suoi 882 tensori.
- **Nessuna modifica ha ancora prodotto un miglioramento che abbia superato il test sigillato.** Quello che funziona oggi è guardare dentro un modello in esecuzione, cambiarlo e provare subito un'idea.
- **Questa copia pubblica** ha superato i suoi test su modelli simulati. Le esecuzioni qui sotto sono state fatte sulla nostra copia. Se uno strumento manca dalla tabella, per questo elenco non ne è stata confermata un'esecuzione reale.

| Eseguiti su | Strumenti |
|---|---|
| **Il Qwen4 completo** | Weight editor, Pulse, Activation trace, Trace comparison, Outlier scan, Tensor names, Attention heads, Damage map, le misure alla base di Layer translator |
| **Il file di Qwen4, senza il modello in esecuzione** | Model inspection, 3D architecture, Coordinates and words, Twin layers, Trail map, MoE scanner, Weight shapes, Layer tracks |
| **Qwen4 ridotto a 4 layer** | Debugger. Sul modello completo è stata provata una sola fermata, al layer 20 |
| **llama.cpp (`llama-server`)** | Weight editor, con Qwen3-4B sulla GPU (Vulkan) e un minuscolo modello di prova sulla CPU. Compare and repair, con Qwen3-4B sulla CPU |
| **Un altro modello** | Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load e Agent sandbox, sul precedente Qwen3.8-Flash-Next |
| **Solo modelli simulati** | Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity, Make a circuit; in Activation trace, "Compare with the original", il breakpoint sugli esperti e "See what decided" |

## Limiti

- **Non tutti i tensori si possono modificare.** Il motore deve tenere i pesi in memoria GPU mappata nel proprio processo. Se `llama-server` legge il file tramite mmap, clicca prima su **Make editable**.
- **Alcuni strumenti funzionano solo su Gufo:** Pulse, le schede Trace, Answer grid, Expert board, Word circuit, Subjects, gli strumenti che richiedono un motore con patch (sotto) e, nel Weight editor, gli esperti dell'ultima domanda e i concetti. Pulse e le schede Trace leggono solo Qwen4-35B-A3B su Gufo 0.42.0, da una build che conserva i simboli. Gli altri strumenti che usano il modello in esecuzione non sono bloccati su `llama-server`, ma lì sono stati eseguiti solo Weight editor e Compare and repair, e Persistent edits e Agent sandbox cercano il modello sulla porta 8091. Molti presuppongono anche un modello mixture-of-experts.
- **Un effetto vale per le domande che hai misurato.** Non individua "l'esperto responsabile di una capacità" e non predice la qualità di un altro formato GGUF.
- **Alcuni strumenti richiedono un motore con patch:**

  | Patch | Strumenti | Per |
  |---|---|---|
  | [`engine/gufo-debugger`](../../engine/gufo-debugger) | Debugger, Restore by layer | Gufo 0.42.0 e Qwen4-35B-A3B, senza MTP |
  | [`engine/gufo-capture`](../../engine/gufo-capture) | Attention heads, Layer translator, Creativity, Make a circuit | Gufo 0.42.0. Carica una seconda copia di Qwen4: circa 38 GB di memoria della GPU |
  | [`engine/gufo-residency`](../../engine/gufo-residency) | Partial load, per spostare i layer e registrare l'uso degli esperti | Gufo 0.37.0 e Qwen3.8-Flash-Next. Per Qwen4 non ce n'è ancora una |

- **Alcuni file non sono inclusi:** i profili per Expert pruning (li crea [`experiments/pruning_search.py`](../../experiments/pruning_search.py)), la direzione della spinta per Creativity (`creativity/push.npy`) e un preset di modifica adatto a Qwen4.
- **Portoghese nel codice.** Gli identificatori e le domande inviate al modello sono in portoghese. Le schede più recenti vengono tradotte sullo schermo da un dizionario, e una frase che manca nel dizionario compare in portoghese.

## Risultati tecnici

Appunti su cose che abbiamo misurato mentre costruivamo questo strumento, da un modello su una macchina, non sottoposti a revisione paritaria. Ognuno dice che cosa non è stato misurato e dove fallisce; il riassunto è in [`findings`](../../findings/README.md).

- [Uno sconfinamento di 4 KB quando si scrive nella memoria della GPU tramite /proc/PID/mem](../../findings/03-vram-write-spill.md): su amdgpu, una scrittura non allineata può cambiare un altro tensore.
- [Verifica di una modifica dei pesi scelta dal modello stesso](../../findings/04-self-edit-controls.md): una direzione casuale si è rivelata un controllo debole.
- [Mescolare le righe di una matrice](../../findings/05-sideways-step.md): le risposte si spostano nei due sensi prima che il modello peggiori.
- [Leggere e scrivere una risposta sì/no a profondità diverse](../../findings/08-depth-read-write.md): una sola direzione aggiunta trasforma "No" in "Yes" (sì) in 11 coppie su 11 mai viste.
- [Ruotare neuroni scelti o modificare una direzione: un confronto](../../findings/02-neuron-rotation.md): scegliere i neuroni conta; rispetto alla direzione il risultato non è conclusivo.
- [Quanto bene l'indicizzatore dell'attenzione sparsa ordina l'attenzione densa](../../findings/01-indexer-lens.md): i blocchi che sceglie contengono 0.583 della massa di attenzione nel suo stesso layer.
- [Direzioni emotive durante la risposta del modello stesso](../../findings/12-own-reply-route.md): il layer in cui entra una spinta decide quanto è stabile la frase.
- [Leggere le emozioni prima della risposta](../../findings/11-reading-emotions.md): ciò che prova chi scrive è riconosciuto nel 52% di 100 racconti nuovi, tra 22 nomi.
- [Quali parole appartengono a un tema](../../findings/10-theme-threshold.md): una sola soglia per tutti i temi è corretta nel 96% dei casi.
- [Una spinta di curiosità e un freno di sazietà](../../findings/07-curiosity-satiety.md): risultato negativo su 40 rompicapi con brocche d'acqua.

## Progetti collegati

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): vedi i pesi di un modello come forme.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): i metodi di modifica in una piccola libreria numpy.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): guarda dentro ogni esperto di un modello GGUF senza caricarlo.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): leggi tutto ciò che un file GGUF dice di un modello e confronta due file.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): il Debugger come progetto separato, con un motore simulato per provarlo senza GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): la scheda Partial load come progetto separato, con un motore simulato per provarla senza GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): metti alla prova i tuoi test danneggiando il modello di proposito.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): che cosa è cambiato tra due file GGUF, tensore per tensore.
- [finetune-diff](https://github.com/Aero-by-AI/finetune-diff): che cosa ha cambiato un fine-tuning, senza scaricarlo. È anche la scheda Fine-tune changes.
- [weights-mcp](https://github.com/Aero-by-AI/weights-mcp): permette all'IA che già usi di leggere, confrontare e controllare file GGUF, e di leggere il modello in esecuzione in questo pannello. Può anche modificare quel modello, se lo attivi.
- [demiurge](https://github.com/Aero-by-AI/demiurge): un motore che esegue Qwen4 dal disco, mostra quali parti hanno scelto una parola e le toglie per verificarlo.
- [pulse-core](https://github.com/Aero-by-AI/pulse-core): un piccolo linguaggio per scrivere circuiti che entrano in un modello e ne escono. Girano in Demiurge.
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): Qwen4-35B-A3B smontato: ogni tensore, le sue equazioni e come è stata verificata ogni affermazione.
- [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi): la ricerca dell'auto-miglioramento ricorsivo dietro questi strumenti, con i numeri e gli errori.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): impara come funziona un modello al suo interno, con pagine 3D interattive.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): quali esperti di uno strato corrispondono agli esperti di un altro, dal solo file del modello.
- [trail-map](https://github.com/Aero-by-AI/trail-map): per quanto tempo ogni testa SSM di un modello tende a ricordare, dal solo file del modello.
- [part-cards](https://github.com/Aero-by-AI/part-cards): che cosa legge, scrive e calcola ogni tipo di tensore, con la riga di codice del motore che lo mostra.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): leggi e modifica i pesi di un modello linguistico mentre è in esecuzione.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): lascia che il modello lavori sui propri pesi dentro una scatola chiusa, e alla fine annulla tutto.

## Comunità

Domande, risultati e idee sono benvenuti sul [Discord di Live weights](https://discord.gg/Xqzf6Md7jb).

## Sostieni il progetto

Aiutami a migliorare il mio laboratorio, i miei esperimenti e questi strumenti. Ogni donazione va in attrezzatura, RAM e bolletta della luce.

[![Dona con PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), solo rete Bitcoin:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Invia più di 0.000005 BTC: importi inferiori potrebbero non essere accreditati.

**USDT, solo BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Invia più di 0.01 USDT: importi inferiori potrebbero non essere accreditati.

**USDT, solo Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Invia più di 0.01 USDT: importi inferiori potrebbero non essere accreditati.

## Licenza

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). Le patch per Gufo sono MIT: vedi [NOTICE](../../NOTICE).

## Perché esiste questo progetto

Che cominci l'era dell'esplorazione, interattiva e in tempo reale. I pesi girano sulla tua macchina: puoi aprirli, leggerli e cambiarli. Difendi sempre il diritto di studiare, costruire, modificare, adattare e possedere il tuo hardware e il tuo software. Tutto questo è stato costruito con conoscenze che appartengono all'umanità. Non lasciare che diventi un prodotto chiuso nelle mani di pochi.
