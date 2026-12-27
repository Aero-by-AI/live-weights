[English](../../../docs/README.md) · [中文](../../zh/docs/README.md) · [हिन्दी](../../hi/docs/README.md) · [Español](../../es/docs/README.md) · [العربية](../../ar/docs/README.md) · [Hrvatski](../../hr/docs/README.md) · [Български](../../bg/docs/README.md) · **Italiano** · [Deutsch](../../de/docs/README.md)

# Documentazione

Parti da qui se vuoi usare live-weights, comandarlo da uno script o modificarne il codice. Per sapere che cos'è il progetto, vedi il [README principale](../README.md).

| Guida | Leggila per |
|---|---|
| [Primi passi](getting-started.md) | Installarlo, aprire il pannello, fare una prima modifica e annullarla |
| [Le schede](tabs.md) | Sapere che cosa fa ogni scheda, passo per passo, e che cosa lascia attivo |
| [Come funziona](internals.md) | Capire come un modello in esecuzione viene trovato, modificato e rimesso a posto |
| [API HTTP, riga di comando e MCP](api.md) | Comandarlo da uno script o collegare un agente |
| [Risoluzione dei problemi](troubleshooting.md) | Cercare un messaggio di errore |
| [Modificare il codice](development.md) | Aggiungere una scheda, eseguire i test |
| [Che cosa fa ogni file](files.md) | Orientarti nel repository |

Su singoli strumenti:

- [Caricamento parziale](partial-load.md)
- [Le 16 regole della modifica minima](minimal-edit-rules.md)
- [Breakpoint sui layer per Gufo](../../../engine/gufo-debugger/README.md) e [il loro protocollo](../../../engine/gufo-debugger/PROTOCOL.md)
- [Cattura dell'attenzione, spegnimento delle teste e spinta sullo stato per Gufo](../../../engine/gufo-capture/README.md)
- [Spostare i layer e registrare l'uso degli esperti](../../../engine/gufo-residency/README.md)
- [Spia dei layer](../../../engine/layer-spy/README.md)
- [Esempio: sostituire una risposta](../../../examples/answer-swap/README.md)
- [Esempio: il modello sceglie una modifica ai propri pesi](../../../examples/self-edit/README.md)

## Parole usate qui

| Parola | Significato |
|---|---|
| Tensore | Un blocco di pesi con un nome, come `blk.20.ffn_down_shexp.weight`. `blk.20` è il layer 20 |
| Riga, colonna, blocco | Posizione dentro un tensore. Nei tensori degli esperti, ogni blocco è un esperto |
| Esperto | Una delle piccole reti di un layer in un modello mixture-of-experts. Un router ne sceglie alcune per ogni parola |
| Direzione | Un elenco di numeri, uno per ogni dimensione dello stato del modello. Rimuoverla significa che il layer smette di scrivere lungo di essa |
| Intensità | Quanto si spinge una modifica lungo una direzione. 0 è nessun cambiamento, 1 è ablazione, 2 è riflessione |
| Ablazione | Rimuovere una direzione da ciò che un layer scrive. Con intensità 2 la direzione viene invece invertita: riflessione |
| Amplificazione | L'opposto: il layer scrive di più lungo la direzione |
| Controllo casuale | La stessa modifica con una direzione casuale o numeri casuali. Un effetto che ha anche il controllo non è un effetto |
| Ripristinare | Ricopiare i byte originali dal file GGUF |
