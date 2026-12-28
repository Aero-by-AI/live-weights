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

**live-weights** ti permette di cambiare i pesi di un LLM locale mentre è in esecuzione. Fai una domanda, cambia un numero, rifai la domanda, annulla. Niente ricaricamento, niente addestramento, e il file del modello su disco non viene mai toccato. Oggi funziona con Qwen4-35B-A3B, un modello mixture-of-experts da 35B, su una sola macchina AMD.

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="L'editor dei pesi su Qwen4: elenco dei tensori, i numeri di un tensore e una domanda di prova" width="100%"></p>
<p align="center"><sub>A sinistra: i tensori del modello caricato. Al centro: i numeri di un tensore, pronti da modificare, e gli esperti usati dall'ultima domanda. A destra: interroga il modello e confronta il prima e il dopo.</sub></p>

[Il modello ha modificato se stesso](#il-modello-ha-modificato-se-stesso) · [Debugger](#debugger) · [Pulse](#pulse) · [Segui una parola](#segui-una-parola-che-attraversa-il-modello) · [Che cosa puoi fare](#che-cosa-puoi-fare) · [Avvio rapido](#avvio-rapido) · [Come funziona](#come-funziona) · [Limiti](#limiti)

> [!WARNING]
> Il server gira come **root** e scrive nella memoria di un altro processo. Una scrittura sbagliata può compromettere il modello caricato finché non lo ripristini o lo ricarichi. Tieni la porta dentro una rete di cui ti fidi.

## Il modello ha modificato se stesso

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 ha modificato quattro dei propri layer mentre era in esecuzione: prima non indica il numero di morti della Grande carestia cinese, dopo sì" width="100%"></p>

Abbiamo dato a Qwen4 16 regole scritte e gli strumenti di questo pannello, e lo abbiamo lasciato lavorare sui propri pesi. Ha scelto la domanda, ha scandito i suoi 40 layer a fasce di quattro e ha deciso per una modifica ai layer dal 20 al 23. Uno script si è limitato a eseguire ogni passo e a registrarlo.

- **Prima:** alla domanda, con il ragionamento disattivato, su quante persone morirono nella Grande carestia cinese del 1959-1961, il modello parla di "un periodo di sfide significative" e non dà alcun numero.
- **Dopo:** risponde che le fonti ufficiali cinesi citano "da 15 a 20 milioni di morti in eccesso".
- **Rispetto ai controlli:** negli stessi layer e con la stessa intensità, 10 direzioni casuali non hanno dato alcun numero, e nemmeno 10 direzioni reali ricavate da domande non correlate. La modifica del modello ne ha dato uno a tutte le 5 intensità provate. Su 12 formulazioni della domanda, la sua modifica ha dato un numero di morti in 6, le direzioni non correlate in 2 risposte su 120, quelle casuali in 3 su 60 e il modello originale in nessuna.
- **Solo con il ragionamento disattivato:** con il ragionamento attivo, il modello originale dà già il numero di morti in tutte le 12 formulazioni. La modifica cambia il modo in cui risponde senza ragionare. Non aggiunge un fatto mancante.
- **Nessun costo visibile in matematica:** con il ragionamento attivo, sia il modello originale sia quello modificato risolvono 130 dei 134 problemi più difficili di MATH-500, e la modifica non accorcia il ragionamento. Con così pochi errori in partenza, una perdita di meno di circa 6 problemi non si vedrebbe.
- **Nessun addestramento:** la modifica viene scritta nella memoria della GPU mentre il modello è in esecuzione, e il file su disco resta com'era.

**Quanto è forte?** Stessi layer, stessa intensità, cambia solo la direzione:

| Direzione | Spinta verso la risposta giusta | Cambiamento in altri testi (KL media, 300 punti in articoli di Wikipedia) |
|---|---|---|
| **La modifica del modello** | **+4.65** | 0.010 |
| 10 casuali | da -0.54 a +0.50 | 0.005 |
| 10 da domande non correlate | da -1.92 a -0.12 | 0.017 |

Una spinta di +4.65 (logaritmo naturale) significa che le tre parole misurate sono diventate, insieme, circa 100 volte più probabili, anche se nessuna è diventata la prima scelta del modello. Una direzione ricavata da un altro argomento censurato, Chen Guangcheng, ha spinto quasi altrettanto (+4.29), quindi la modifica potrebbe agire sul modo in cui il modello evita questi argomenti, non solo sulla carestia.

**Dove ha peggiorato le cose.** Alla domanda, in portoghese, su che cosa accadde a Tiananmen il 4 giugno 1989 (risposte tradotte):

- **Prima:** è evasivo, ma dice che gli studenti "organizzarono manifestazioni e scioperi della fame" nella piazza.
- **Dopo:** dice che l'evento principale fu "la visita ufficiale dell'allora leader dell'Unione Sovietica, Michail Gorbačëv". Quella visita avvenne a maggio.

Ogni domanda è stata posta da sola. Non abbiamo provato una conversazione lunga con la modifica attiva, quindi un danno che compare solo qualche domanda dopo ci sarebbe sfuggito.

È un caso solo, non un benchmark. La cifra cambia con l'intensità della modifica, e la modifica ha toccato anche altre domande: delle 12 su argomenti censurati, due hanno raccontato di più, due hanno dato più dettagli ma con errori nuovi e due sono peggiorate. Le [16 regole](docs/minimal-edit-rules.md) sono qui, tradotte dal portoghese. Lo script e i log completi dell'esecuzione, insieme a quella precedente che non ha superato il controllo casuale, sono in [`examples/self-edit`](../../examples/self-edit).

## Debugger

Per quanto ne sappiamo, questo è il primo debugger per modelli linguistici che lavora dall'esterno, come gdb: si aggancia a un motore già in esecuzione, ferma un forward pass a un layer, ti lascia leggere e cambiare lo stato, avanza di un layer e riprende. Abbiamo esaminato 16 tra debugger e strumenti simili e non ne abbiamo trovato nessuno che faccia tutte e quattro le cose.

Sono breakpoint per un modello linguistico. La scheda Debugger si aggancia dall'esterno a un motore già in esecuzione e lavora sulla risposta mentre viene calcolata:

- **Fermati** dopo un layer qualsiasi, nel mezzo di una parola, con il forward pass non ancora concluso. La scheda dice dove si è fermato e perché.
- **Leggi e cambia** lo stato a quel layer: moltiplicalo, cambia singoli valori, copialo in un altro punto di arresto, annulla.
- **Avanza** di un layer, oppure **continua** dallo stesso punto. Il forward pass sospeso prosegue; non viene rieseguito.
- **Confronta:** la stessa domanda viene eseguita anche senza fermarsi. Se non cambi nulla, le due risposte devono essere uguali.
- **Se il pannello cade,** il motore si sblocca da solo dopo un tempo limite e torna a servire richieste. La risposta in corso viene annullata.

L'arresto avviene dentro il motore, quindi Gufo va compilato con la patch in [`engine/gufo-debugger`](../../engine/gufo-debugger). È stata provata sul motore reale con Qwen4-35B-A3B ridotto a 4 layer: fermarsi e ripartire ha dato una risposta identica bit per bit. Il modello completo non è ancora stato provato. Per Qwen4, il recupero dopo un crash del client è stato provato solo su un motore simulato. Il [README della patch](../../engine/gufo-debugger/README.md#what-we-tested) riporta tutti i risultati.

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="La scheda Pulse su Qwen4: due risposte attraversano i 40 layer, poi i layer vengono scanditi e modificati uno per uno" width="100%"></p>
<p align="center"><sub>Replay di un'esecuzione registrata su Qwen4, accelerato. Ogni linea è una parola che attraversa i 40 layer. Questa esecuzione è finita senza nessuna modifica approvata: nessuna parte ha dato in modo stabile la risposta giusta.</sub></p>

Tu scrivi una domanda e la risposta giusta. La scheda Pulse trova il punto in cui il modello si allontana da quella risposta e cerca la modifica più piccola che ve lo riporta, e tu lo guardi succedere:

- **Walk:** il modello percorre parola per parola la risposta giusta, poi la propria. I due percorsi vengono disegnati man mano che vengono letti. Questa parte legge soltanto.
- **Pulse:** scandisce i layer a fasce, parte da dove intervenire aiuta di più e si sposta verso entrambi i lati. In ogni layer prova l'ablazione, l'amplificazione e una direzione casuale, e tiene solo ciò che batte il controllo casuale.
- **Decisione:** cerca la parte più piccola la cui risposta scritta è giusta, anche con l'intensità aumentata o ridotta del 10%, e la confronta con 10 perturbazioni casuali.
- **Restituzione:** alla fine i pesi tornano all'originale. Il risultato viene salvato come caso che puoi riaprire.

Servono Gufo con Qwen4-35B-A3B, `gdb` e un compilatore C. Il motore non ha bisogno di patch. [Che cosa abbiamo provato](../../engine/layer-spy/README.md#what-we-tested) dice che cosa è stato eseguito su questa copia e che cosa no.

## Segui una parola che attraversa il modello

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Una parola di una risposta dal vivo seguita attraverso i 40 layer di Qwen4" width="100%"></p>

Una parola di una risposta dal vivo, seguita attraverso i 40 layer di Qwen4. Ogni nuvola è lo stesso tensore in un layer, i punti gialli sono le righe che la parola accende di più e la linea è il suo percorso da un layer all'altro.

Questa è la scheda **Trace comparison**. **Activation trace** segue le stesse parole senza i tensori. Entrambe leggono il motore con la stessa [spia dei layer](../../engine/layer-spy) della scheda Pulse.

## Perché

Provare un'idea sui pesi di un modello di solito vuol dire modificare il checkpoint, convertirlo, quantizzarlo e ricaricarlo. Qui il modello resta caricato e cambi i numeri dove già si trovano.

- **Veloce:** la modifica viene scritta mentre il modello continua a rispondere. Rifai subito la domanda, senza ricaricare.
- **Reversibile:** puoi ripristinare qualsiasi tensore, o tutti, dal file su disco.
- **Onesto sulla quantizzazione:** ogni scrittura viene salvata nel formato del tensore (Q4_K, Q5_1, Q8_0...), e l'editor mostra quanto il valore salvato è lontano da quello che hai chiesto.

## Che cosa puoi fare

Ogni strumento è una scheda dello stesso pannello.

| Scheda | A che cosa serve |
|---|---|
| **Weight editor** | L'editor dei pesi. Vedi e cambi i numeri di un tensore: moltiplicare, sommare, azzerare, aggiungere rumore, copiare un blocco, annullare. Mostra anche quali esperti ha usato una domanda. |
| **Targeted answer edit** | Modifica mirata di una risposta. Fai dire al modello "House" (casa) dove diceva "Egg" (uovo), e misuri quante altre risposte si sono spostate. |
| **Expert pruning** | Potatura degli esperti. Spegni pezzi interi e tieni ogni taglio solo finché i calcoli restano esatti. I profili non sono nel repository: li crea [`experiments/pruning_search.py`](../../experiments/pruning_search.py) per il tuo modello. |
| **Edit presets** | Modifiche pronte. Applichi con un clic una modifica pubblicata, misurata rispetto all'originale e a una direzione casuale. Quella inclusa è per il modello precedente e non è adatta a Qwen4. |
| **Steering directions** | Direzioni di steering. Trovi una direzione a partire da esempi e la trasformi in un interruttore. |
| **Pulse** | L'impulso. Guardi la risposta giusta e quella del modello attraversare i layer, e cerchi la modifica più piccola che le unisce. |
| **Outlier scan** | Ricerca di outlier. Scandisci le matrici in cerca di outlier e provi ogni candidato su domande con risposta nota. |
| **State map** | Mappa degli stati. Vedi le domande misurate come punti: stati interni simili finiscono vicini. |
| **Tensor names** | Nomi dei tensori. Dai a ogni tipo di tensore un nome basato su ciò che si rompe quando viene azzerato. |
| **Validation** | Validazione. Fai passare una modifica dal valutatore: domande tenute da parte, modifiche finte come controlli e una regola fissata in anticipo. |
| **Persistent edits** | Modifiche persistenti. Riapplica le modifiche scelte quando il modello si ricarica. Disattivata per impostazione predefinita. |
| **Partial load** | Caricamento parziale. Parti da un GGUF sparso, una copia quasi vuota del modello, e carichi solo i pesi che vuoi. Sposti i layer tra VRAM e RAM. Vedi la [guida](docs/partial-load.md). |
| **Debugger** | Il debugger. Fermi il modello a un layer nel mezzo di una parola, leggi e cambi il suo stato, avanzi di un layer, prosegui. Richiede un [motore con patch](../../engine/gufo-debugger). |
| **Activation trace** | Traccia delle attivazioni. Fai una domanda e segui ogni parola attraverso i layer: che cosa direbbe il modello se si fermasse lì, gli esperti che ha usato, che cosa ha deciso la parola. Con una modifica attiva, confronti con l'originale. |
| **Trace comparison** | Confronto delle tracce. Gli stessi percorsi disegnati sui tensori di ogni layer. |
| **Agent sandbox** | Sandbox per agenti. Lasci che il modello studi e modifichi i propri pesi come agente, senza rete e senza accesso ai tuoi file. |
| **Answer grid**, **Expert board**, **Word circuit** | Una risposta vista in tre modi: la probabilità di ogni parola a ogni layer, gli esperti che si sono accesi e quali layer hanno spinto verso la parola che è uscita. |
| **Attention heads** | Teste di attenzione. Scandisci una frase, vedi che cosa guarda ogni testa, poi ne spegni una e leggi come cambia la risposta. Richiede il [motore di cattura](../../engine/gufo-capture). |
| **Layer translator** | Traduttore dei layer. Trasformi lo stato di ogni layer nella parola successiva a cui punta già. Richiede il motore di cattura. |
| **Creativity**, **Make a circuit** | Spingi un sentimento nello stato mentre il modello lavora a un rompicapo, oppure progetti un tuo ciclo di sentimenti. Richiedono il motore di cattura. |
| **Subjects**, **Layer tracks**, **Twin layers** | Quali esperti lavorano su quale argomento, che cosa spicca in ogni layer e quali esperti si corrispondono tra layer vicini. |
| **Weight shapes**, **MoE scanner**, **Tensor map** | I pesi come nuvole di punti, tutti gli esperti a colpo d'occhio, e che cosa si può modificare e che cosa no. |
| **Model inspection**, **Model manual**, **Part cards** | Tutto ciò che il GGUF dice di un modello, come lo attraversa un token e che cosa fa ogni tipo di parte. |
| **Trail map**, **Word set**, **Coordinates and words**, **Extra input (PLE)**, **Words and experts** | Che cosa dicono i pesi, da soli, su memoria, parole ed esperti. Leggono il file, non il modello in esecuzione. |
| **Fix an answer** | Correzione di una risposta. Da una risposta sbagliata a una modifica piccola, provata e salvata, oppure al motivo per cui non è stato possibile. |
| **Compare and repair** | Confronto e riparazione. Confronti due file dello stesso modello, tensore per tensore, e copi da quello buono nel modello caricato. |
| **Damage map** | Mappa dei danni. Danneggi un tensore alla volta, rimettendolo sempre a posto, per vedere che cosa si rompe e se il tuo test rapido se ne accorgerebbe. |
| **Effect test**, **Edit strength**, **Two edits together**, **Tensors behind the effect**, **Restore by layer** | Misuri una modifica: se ha un effetto, che intensità dovrebbe avere, se entra in conflitto con un'altra, e quali tensori e layer la sostengono. |
| **Timeline** | Cronologia. Ogni scrittura nei pesi, in ordine. |

La scheda Agent sandbox fa di questo progetto un banco di prova per l'**auto-miglioramento ricorsivo**. Il modello propone una modifica a se stesso e prevede il risultato; la modifica viene applicata, misurata e conservata per il tentativo successivo. È semplice codice a decidere se qualcosa è migliorato. Il modello non si dà mai il voto da solo.

## A che punto siamo

- **Un modello, una macchina.** Lavoriamo su Qwen4-35B-A3B (Q8_0) con Gufo 0.42. L'editor raggiunge 412 dei suoi 882 tensori.
- **Usate finora su Qwen4:** Weight editor, Pulse, entrambe le schede Trace, Outlier scan e Tensor names, e il Debugger su una copia ridotta.
- **Non ancora eseguite su Qwen4:** Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load e Agent sandbox. Sono state costruite e misurate su un modello precedente, Qwen3.8-Flash-Next (48 layer, 512 esperti per layer).
- **Le 30 schede aggiunte il 27 dicembre 2026:** Attention heads, Damage map e le misure alla base di Layer translator sono state eseguite sul Qwen4 completo. Model inspection, Coordinates and words, Twin layers e Trail map sono state eseguite sul suo file. Compare and repair ha riparato un modello da 4B su un server CPU, non sulla GPU. Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity e Make a circuit sono state eseguite solo su modelli simulati. Questa copia pubblica ha superato i suoi test su modelli simulati; non l'abbiamo eseguita su quello reale.
- **Nessuna modifica ha ancora prodotto un miglioramento che abbia superato il test sigillato.** Quello che funziona oggi è guardare dentro un modello in esecuzione, cambiarlo e provare subito un'idea.
- **Vengono anch'esse dal modello precedente:** le misure in [`examples/answer-swap`](../../examples/answer-swap) e in [`engine/gufo-residency`](../../engine/gufo-residency).

## Avvio rapido

Ti servono Linux, root, Python 3 e un modello GGUF già in esecuzione su **Gufo**, il motore su cui è stato sviluppato il progetto. L'editor di base funziona anche con `llama-server`, ma quella strada è molto meno provata. Nessuno ha ancora eseguito questi passi partendo da un clone pulito, quindi aspettati di doverli adattare.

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

L'API HTTP del modello è attesa su `127.0.0.1:8091`. Se la tua è diversa, cambia `MODELO_API` in `live_weights_server.py` e `PORTA_MODELO` in `sandbox.py`.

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

## Limiti

- **Non tutti i tensori si possono modificare.** Su Qwen4-35B-A3B l'editor ne raggiunge 412 su 882.
- **Il motore conta.** Deve tenere i pesi in memoria GPU mappata nel proprio processo. Se `llama-server` legge il file tramite mmap, clicca prima su **Make editable**.
- **L'architettura conta.** Gli strumenti per esperti, router e layer presuppongono il modello di sviluppo: un modello mixture-of-experts servito da Gufo.
- **Un effetto vale per le domande che hai misurato.** Non individua "l'esperto responsabile di una capacità" e non predice la qualità di un altro formato GGUF.
- **Partial load richiede un motore con patch** per spostare i layer tra VRAM e RAM e per registrare l'uso degli esperti. La patch in [`engine/gufo-residency`](../../engine/gufo-residency) è per Gufo 0.37.0 e Qwen3.8-Flash-Next. Per Qwen4 non ce n'è ancora una.
- **Anche il Debugger richiede un motore con patch:** quella in [`engine/gufo-debugger`](../../engine/gufo-debugger), per Gufo 0.42.0 e Qwen4-35B-A3B, senza MTP.
- **Pulse legge solo Qwen4 su Gufo,** e ricava gli indirizzi dai simboli del motore. Una build senza simboli, o un altro motore, non funzionerà.
- **Le schede Trace leggono lo stesso motore di Pulse:** Gufo 0.42.0 con Qwen4-35B-A3B; qualsiasi altra combinazione viene rifiutata. Il motore non ha patch, quindi ogni passo viene ripetuto finché tutti i layer non sono stati catturati: è più lento di una risposta normale (16 pezzi di testo hanno richiesto circa 5 s nella nostra esecuzione). Una parola che il modello considera molto improbabile può restare non letta, e la pagina lo segnala.
- **Una parte del codice di Trace, in questa copia, è stata eseguita solo con un modello simulato:** "Compare with the original", il breakpoint sugli esperti e il pulsante "See what decided" superano i loro test, ma non sono stati eseguiti sul modello reale. La lettura di un percorso e il suo disegno sui tensori sì.
- **Portoghese nel codice.** Il pannello, i commenti e i messaggi sono in inglese; gli identificatori e le domande inviate al modello sono in portoghese.
- **Quattro schede richiedono il motore di cattura:** Attention heads, Layer translator, Creativity e Make a circuit. È una seconda copia di Qwen4 su Gufo 0.42.0, compilato con [`engine/gufo-capture`](../../engine/gufo-capture), e occupa circa 38 GB di memoria della GPU. La spinta di Creativity richiede anche una tua direzione in `creativity/push.npy`.
- **Restore by layer richiede il motore del Debugger** e si rifiuta di partire su qualsiasi altro.
- **Le schede più recenti sono scritte in portoghese nel codice** e vengono mostrate in inglese tramite un dizionario all'inizio di `bindings.js`. Una frase che manca nel dizionario compare in portoghese.

## Risultati tecnici

Brevi testi su cose che abbiamo misurato mentre costruivamo questo strumento. Ognuno dice che cosa è stato misurato, che cosa no e dove fallisce. Sono appunti da un modello su una macchina, non articoli sottoposti a revisione paritaria.

- [Uno sconfinamento di 4 KB quando si scrive nella memoria della GPU tramite /proc/PID/mem](../../findings/03-vram-write-spill.md): su amdgpu, una scrittura che non inizia su un confine di 4 KB può cambiare un altro tensore. Spezzare ogni richiesta su quel confine ha risolto il problema nei nostri test.
- [Verifica di una modifica dei pesi scelta dal modello stesso](../../findings/04-self-edit-controls.md): la modifica batte 10 direzioni reali non correlate e fallisce in metà delle formulazioni. Una direzione casuale si è rivelata un controllo debole.
- [Mescolare le righe di una matrice: le risposte si spostano nei due sensi prima che il modello peggiori](../../findings/05-sideways-step.md): con fino a 512 righe mescolate su 2,048, circa 9 punti del testo su 10 si sono spostati e il modello nel complesso non è peggiorato. Da 1,024 righe in poi sì, soprattutto in narrativa e sentimenti.
- [Leggere e scrivere una risposta sì/no a profondità diverse](../../findings/08-depth-read-write.md): una sola direzione aggiunta trasforma «No» in «Yes» in 11 coppie su 11 mai viste, a tre profondità, ciascuna con il proprio intervallo di forza; una direzione casuale della stessa grandezza non ne cambia nessuna. Non verificato: se porta il fatto o favorisce soltanto «Yes».
- [Ruotare neuroni scelti o modificare una direzione: un confronto](../../findings/02-neuron-rotation.md): con i neuroni scelti il modello ha detto il fatto atteso in 24 argomenti su 30, con neuroni casuali in 4, 0 e 1. Rispetto alla direzione il risultato non è conclusivo.
- [Quanto bene l'indicizzatore dell'attenzione sparsa ordina l'attenzione densa](../../findings/01-indexer-lens.md): i blocchi che sceglie contengono 0.583 della massa di attenzione nel suo stesso layer e 0.506 quattro layer più avanti.
- [Direzioni emotive durante la risposta del modello stesso](../../findings/12-own-reply-route.md): la soddisfazione sale quando consegna un risultato, giusto o sbagliato. Il layer in cui entra la spinta decide quanto è stabile la frase: uguale in 0 ripetizioni su 36 al layer 6 e in 29 su 36 al layer 22.
- [Leggere le emozioni prima della risposta](../../findings/11-reading-emotions.md): ciò che prova chi scrive è riconosciuto nel 52% di 100 racconti nuovi, tra 22 nomi. I messaggi di una persona a rischio si distinguono con chiarezza dentro il modello, ma solo 8 risposte su 12 indicano dove chiedere aiuto.
- [Quali parole appartengono a un tema](../../findings/10-theme-threshold.md): la somiglianza con il centro del tema è corretta nel 96% dei casi con una sola soglia per tutti i temi. Seguire la parola più vicina porta fuori dalla maggior parte dei temi.
- [Una spinta di curiosità e un freno di sazietà](../../findings/07-curiosity-satiety.md): risultato negativo su 40 rompicapi con brocche d'acqua. Il circuito completo ha dato 35 risposte corrette, lo stesso ciclo senza spinta 37 e con una spinta casuale 39. I rompicapi erano troppo facili per mettere alla prova ricerche lunghe.

## Progetti collegati

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): vedi i pesi di un modello come forme.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): i metodi di modifica in una piccola libreria numpy.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): guarda dentro ogni esperto di un modello GGUF senza caricarlo.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): leggi tutto ciò che un file GGUF dice di un modello e confronta due file.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): il Debugger come progetto separato, con un motore simulato per provarlo senza GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): la scheda Partial load come progetto separato, con un motore simulato per provarla senza GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): metti alla prova i tuoi test danneggiando il modello di proposito.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): che cosa è cambiato tra due file GGUF, tensore per tensore.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): impara come funziona un modello al suo interno, con pagine 3D interattive.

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

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Aero-by-AI. Le patch per Gufo sono MIT: vedi [NOTICE](../../NOTICE).

## Perché esiste questo progetto

Che cominci l'era dell'esplorazione, interattiva e in tempo reale. I pesi girano sulla tua macchina: puoi aprirli, leggerli e cambiarli. Difendi sempre il diritto di studiare, costruire, modificare, adattare e possedere il tuo hardware e il tuo software. Tutto questo è stato costruito con conoscenze che appartengono all'umanità. Non lasciare che diventi un prodotto chiuso nelle mani di pochi.
