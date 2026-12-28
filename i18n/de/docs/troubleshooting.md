[English](../../../docs/troubleshooting.md) · [中文](../../zh/docs/troubleshooting.md) · [हिन्दी](../../hi/docs/troubleshooting.md) · [Español](../../es/docs/troubleshooting.md) · [العربية](../../ar/docs/troubleshooting.md) · [Hrvatski](../../hr/docs/troubleshooting.md) · [Български](../../bg/docs/troubleshooting.md) · [Italiano](../../it/docs/troubleshooting.md) · **Deutsch**

# Fehlerbehebung

Zurück zur [Dokumentation](README.md).

## Starten und verbinden

| Du siehst | Warum | Das hilft |
|---|---|---|
| `Run with sudo.` | Einen anderen Prozess zu lesen erfordert root | Starte es mit `sudo` |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | Es wurde kein laufendes `gufo serve` oder `llama-server` gefunden, dessen Gewichte erreichbar sind | Lade zuerst das Modell. Auf der Kommandozeile gibst du mit `--pid N` einen Prozess an |
| `Process N has no --model on its command line` | Der Pfad des Modells wird dort ausgelesen | Starte die Engine mit `--model PATH` |
| `local network only` | Deine Adresse ist nicht in `PESOS_REDES` | Trag dein Netzwerk ein und starte den Server neu |
| `This operation is owner-only` | Du bist auf dem Rechner, auf dem das Modell läuft, oder in einem SSH-Tunnel dorthin | Öffne das Panel [von einem anderen Rechner aus](getting-started.md#wer-bearbeiten-darf) oder schick den [Eigentümerschlüssel](api.md#wer-was-aufrufen-darf) mit |
| Direkt nach dem Laden weniger Tensoren als erwartet | Das Modell wurde noch geladen | Warte und klick auf **Refresh** |

## Bearbeiten

| Du siehst | Warum | Das hilft |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | Die Engine hält keine einfache Kopie dieses Tensors auf der GPU | Er lässt sich nicht bearbeiten. Wähle einen anderen |
| `Type X cannot be read as numbers here yet` | Dieses Format braucht den Quantisierer von llama.cpp | Setze `PESOS_GGML` auf die `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | Dort zu schreiben könnte die Datei verändern | Klick auf **Make editable** |
| `Part X is already edited by Y` | Diese Zeilen gehören einem anderen Tab | Tu, was die Meldung sagt; meistens musst du die Änderung in jenem Tab ausschalten |
| `The model is answering another client` | Eine Anfrage wurde nicht innerhalb von 90 Sekunden fertig, deshalb wurde nichts geschrieben | Beende das andere Programm oder versuch es später noch einmal |
| `Could not close the model port (iptables)` | `iptables` fehlt oder ist nicht erlaubt | Installiere es. Es wurde nichts geschrieben |
| `"X" touched more than 256 MB and keeps no undo` | Die Operation war zu groß, um eine Kopie zu behalten | Benutze **Restore** |
| `This edit belongs to model X` | Gespeicherte Änderungen passen nur zu dem Modell, auf dem sie entstanden sind | Lade dieses Modell |
| Die Antwort ändert sich nicht | Die Änderung ist vielleicht zu klein, oder die Engine benutzt eine eigene Kopie dieses Tensors | Prüfe den Wert unter **Numbers**. Bei `llama-server` auf der CPU starte ihn mit `--no-repack` |

## Andere Programme erreichen das Modell nicht

Der Port ist geschlossen, solange irgendein Gewicht von der Datei abweicht.

1. Sieh in der Kopfzeile nach, wie viele Tensoren bearbeitet sind. Klick auf **Restore all**.
2. Wenn in einem Tab ein Schalter an ist, schalte ihn aus.
3. Wenn der Server bei geschlossenem Port beendet wurde, starte ihn neu und öffne das Panel: Der Port öffnet sich, sobald die Gewichte mit der Datei übereinstimmen.
4. Wenn der Server nicht startet, sieh dir die Regel mit `sudo iptables -S OUTPUT | grep pesos-janela` an. Lade zuerst das Modell neu, damit keine Änderung übrig bleibt, und entferne dann diese Regel.

## Das Modell antwortet Unsinn

Die Änderung war zu stark oder an einer empfindlichen Stelle. **Restore all** bringt es zurück. Wenn das Panel nicht reagiert, lade das Modell neu.

## Schichten und Experten lesen

| Du siehst | Warum | Das hilft |
|---|---|---|
| `install gdb` oder `gdb could not attach to the engine` | `gdb` ermittelt die Adressen, einmal pro Ladevorgang | Installiere es. Prüfe, dass kein anderer Debugger angehängt ist |
| `install a C compiler` | Der Layer Spy wird bei der ersten Benutzung gebaut | Installiere `gcc` oder `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse und die Trace-Tabs kennen nur Qwen4 auf Gufo | Benutze dieses Modell und einen Gufo-Build mit Symbolen |
| `another program keeps using the model` | Eine Messung zählt nur, wenn sie allein lief | Beende das andere Programm |
| `Before any edit the answer already has "X"` | Eines deiner richtigen Wörter kommt schon in der ursprünglichen Antwort vor | Wähle Wörter, die nur in einer richtigen Antwort stehen |
| `The reader could not read the layers in this answer; try another question.` | Jede Schicht eines Wortes muss erfasst werden, während die Engine arbeitet, und das hat diesmal nicht geklappt | Versuch es mit einer anderen Frage |
| `This tensor has not been drawn yet.` | Trace comparison zeichnet im Hintergrund | Warte und sieh noch einmal nach |
| `No tensor is edited now` | Es gibt nichts, was sich mit dem Original vergleichen ließe | Mach zuerst eine Änderung |
| `The running model cannot stop at a layer` | Der Debugger braucht die gepatchte Engine | Siehe [ihre README](../../../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | Starte die Engine ohne MTP |

Etwas anderes? Öffne ein [Issue](https://github.com/Aero-by-AI/live-weights/issues) mit der Meldung, der Version der Engine und dem Dateinamen des Modells.
