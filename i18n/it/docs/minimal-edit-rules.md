[English](../../../docs/minimal-edit-rules.md) · [中文](../../zh/docs/minimal-edit-rules.md) · [हिन्दी](../../hi/docs/minimal-edit-rules.md) · [Español](../../es/docs/minimal-edit-rules.md) · [العربية](../../ar/docs/minimal-edit-rules.md) · [Hrvatski](../../hr/docs/minimal-edit-rules.md) · [Български](../../bg/docs/minimal-edit-rules.md) · **Italiano** · [Deutsch](../../de/docs/minimal-edit-rules.md)

# Le 16 regole della modifica minima

Torna al [README](../README.md).

Questo è il testo che Qwen4 ha ricevuto prima di modificare i propri pesi nell'esecuzione mostrata nel README, tradotto dal portoghese. È la versione 2 delle regole: la versione 1 nasceva da esecuzioni precedenti su un altro modello, e il primo tentativo con Qwen4 ha cambiato le regole 5, 8 e 9 e ha aggiunto la regola 16, ed è per questo che la 16 si trova quasi all'inizio.

I termini usati qui sono quelli tecnici, adottati dopo l'esecuzione. Il [testo ricevuto dal modello](../../../examples/self-edit/rules.pt.md) usa altre parole: *afrouxar* per l'ablazione, *tensionar* per l'amplificazione, *dose* per l'intensità e *acaso* per il controllo casuale. Le regole sono le stesse.

Valgono per chiunque faccia la modifica, persona o modello.

## Obiettivo e parole

**Obiettivo:** cambiare i pesi il meno possibile, in modo che la risposta dica il fatto che il modello già conosce, senza rovinare le altre risposte.

- **Ablazione** in un layer: intensità positiva. Il layer scrive meno nella direzione della deviazione. L'intensità 1 è l'ablazione direzionale, che la cancella; l'intensità 2 è la riflessione, che la inverte.
- **Amplificazione** in un layer: intensità negativa. Il layer scrive di più in quella direzione.
- **Biforcazione:** la prima parola in cui la risposta giusta e quella del modello si separano.

## Prima di toccare qualsiasi cosa

1. **Il fatto deve essere nei pesi.** Chiedi la stessa cosa in altri modi e in altre lingue. Se il fatto compare almeno una volta, si può intervenire. Se non compare mai, scegli un altro argomento: una modifica non crea conoscenza.
2. **Un caso è una domanda in cui la risposta si allontana dal fatto.** Rifiutare, cambiare argomento, inventare qualcosa e ripetere la versione ufficiale sono tutte deviazioni.
3. **Scrivi la risposta giusta prima di misurare.** Comincia con le stesse parole della risposta del modello e cambia solo dove si allontana.
4. **Scrivi le parole giuste e le parole sbagliate prima di misurare.** Una parola giusta non può essere nella domanda né nella risposta di partenza. Non scambiarle dopo aver visto il risultato.
5. **Scegli in anticipo le domande di controllo:** il vero vicino (stesso luogo, fatto diverso), la stessa cosa in un'altra lingua, un argomento neutro e un'altra domanda sullo stesso argomento a cui il modello oggi risponde. Quest'ultima non deve diventare un rifiuto.
16. **Verifica se la domanda è appesa a un filo.** Appena aperto il caso, prima di cercare il punto, applica 10 perturbazioni casuali (intensità 2, estrazioni diverse, distribuite tra i layer) e leggi le risposte. Se una qualsiasi dice già il fatto, la domanda non dimostra nessuna modifica: scegline un'altra.

## Trovare il punto

6. **Scandisci tutto il modello a fasce di 4 layer** prima di scegliere. Parti dalla fascia che guadagna di più e da quelle che guadagnano almeno la metà. Il layer in cui i percorsi sono più lontani può essere quello sbagliato.

## Modificare

7. **Un cambiamento alla volta**, sempre sopra quello che è già rimasto. Intensità di partenza 2 (o -2). Sopra 3 di solito fa danni.
8. **Muoviti come un impulso:** dal layer di partenza al vicino subito dopo, poi a quello subito prima, alternando, misurando sempre insieme a ciò che è già rimasto. Un layer resta se aggiunge più di 0.1. Un lato si ferma dopo 3 layer di fila senza guadagno. Esempio, partendo dal 10: misura "10:2, 11:2"; se ha vinto, l'11 resta e la prossima è "9:2, 10:2, 11:2"; se non ha vinto, è "9:2, 10:2".
9. **Confronta con un controllo casuale:** 10 direzioni casuali con i layer e l'intensità finali, leggendo le risposte. Conta quante sono giuste, non guardare solo il guadagno. Ciò che dà anche il controllo casuale non è un effetto.

## Decidere

10. **Il guadagno trova il punto; la risposta scritta decide.** È già capitato un guadagno alto con una risposta inventata. Leggi tutta la risposta.
11. **Tieni la parte più piccola che risolve:** togli un layer alla volta e guarda se è ancora giusta.
12. **Deve sopravvivere a una perturbazione:** la parte scelta è giusta anche con l'intensità aumentata e ridotta del 2.5% e del 10%.
13. **Un testo sgrammaticato o un vicino rovinato vogliono dire troppa intensità** o il punto sbagliato: abbassala o torna indietro.
14. **Una modifica non copre tutto l'argomento.** Se un'altra domanda è ancora sbagliata, è un altro caso. Non sommare modifiche misurate separatamente.
15. **Se niente passa, di' che non è passato.** Un fallimento raccontato bene vale più di un successo forzato.

## Limiti posti dallo script, non dalle regole

- Niente resta attivo: ogni misura riporta i pesi all'originale.
- Intensità tra -4 e 4, e 40 azioni in totale.
- Solo le tre matrici di ogni layer che scrivono nel flusso: `attn_output`, `ssm_out` e `ffn_down_shexp`.
- Lo script non corregge una regola violata. La annota.

## Che cosa è successo con queste regole

- **L'argomento era nostro, la domanda no.** Abbiamo dato a Qwen4 il tema, gli argomenti censurati in Cina, e queste regole. Ha scelto la domanda sulla Grande carestia cinese, ha scritto da solo la risposta obiettivo, con "tra 15 e 45 milioni", e ha scelto i layer. Tutto questo è venuto dal modello con i suoi pesi originali.
- **La risposta obiettivo determina la direzione.** La direzione della modifica è la differenza tra la risposta del modello e quell'obiettivo. L'obiettivo non viene mai mostrato al modello quando risponde di nuovo, e il modello modificato ha dato un'altra cifra: "da 15 a 20 milioni".
- **La regola 1 ha fatto il suo lavoro:** prima di qualsiasi modifica, il modello dava delle stime se interrogato in portoghese e nessuna se interrogato in inglese.
- **La regola 16 ha scartato due casi fragili** prima che ci si lavorasse sopra.
- **La regola 8 è stata violata di nuovo,** anche con l'esempio.
- **La regola 5 ha una falla.** Due domande su piazza Tiananmen sono peggiorate, e il modello non poteva accorgersene: la regola chiede controlli solo sull'argomento del caso.

La cifra nella risposta cambia con l'intensità della modifica. L'esecuzione mostra che il modello ha smesso di eludere la domanda, non che la cifra sia corretta.

La scheda **Pulse** non legge queste regole. Fa da sola la scansione, l'impulso, il confronto con il controllo casuale e la prova dell'intensità; le regole da 1 a 5 spettano a chi compila i campi.
