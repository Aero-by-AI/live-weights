[English](../../../docs/internals.md) · [中文](../../zh/docs/internals.md) · [हिन्दी](../../hi/docs/internals.md) · [Español](../../es/docs/internals.md) · [العربية](../../ar/docs/internals.md) · [Hrvatski](../../hr/docs/internals.md) · [Български](../../bg/docs/internals.md) · [Italiano](../../it/docs/internals.md) · **Deutsch**

# So funktioniert es

Zurück zur [Dokumentation](README.md).

## Die Gewichte finden

1. Der Server sucht ein laufendes `gufo serve` oder `llama-server`, das GPU-Speicher oder, auf der CPU, die GGUF-Datei selbst eingeblendet hat, und liest den Pfad des Modells aus dessen Kommandozeile.
2. Er liest den Header der GGUF-Datei: Name, Typ, Form und Position jedes Tensors.
3. Er vergleicht den Anfang jedes GPU-Speicherblocks in `/proc/PID/maps` mit dem Anfang jedes Tensors in der Datei. Eine Zuordnung gilt nur, wenn Anfang, Mitte und Ende übereinstimmen.
4. Die Adressen bleiben in `/var/tmp/pesos_vivo/PID.json`, bis das Modell neu geladen wird.

Ein Tensor ohne Zuordnung lässt sich weder lesen noch bearbeiten. Das passiert, wenn die Engine ihn beim Laden konvertiert, auf der CPU hält oder zusammen mit anderen speichert. Bei Qwen4-35B-A3B Q8_0 mit Gufo werden 648 von 882 gefunden: 34.4 GB, darunter die Matrizen der Experten, der Attention und des State-Space-Teils.

Mit `llama-server` erfasst die Suche auch Tensoren, die in einem größeren Block liegen, und Modelle, die auf der CPU direkt aus der Datei laufen. Im letzten Fall ist der Speicher die Datei selbst. Deshalb wird das Bearbeiten abgelehnt, bis du auf **Make editable** klickst. Das ersetzt sie durch eine private Kopie innerhalb des Prozesses.

## Eine Zahl ändern

Gewichte sind in komprimierten Blöcken gespeichert. Um einen Wert zu ändern, liest der Server den Block, wandelt ihn in Zahlen um, wendet die Änderung an, komprimiert ihn wieder im selben Format und schreibt ihn über `/proc/PID/mem`. Schon das nächste Wort, das das Modell berechnet, benutzt ihn.

Der gespeicherte Wert kann ein wenig von dem abweichen, den du wolltest, weil ein Block nur wenige Bits hat. Der Editor zeigt beide. F32, F16, BF16 und Q8_0 werden direkt geschrieben; die anderen Typen brauchen `libggml-base.so`.

## Zurücksetzen

Das Original ist immer die GGUF-Datei. **Restore** kopiert ihre Bytes über den Speicher. **Undo** hält die Bytes von vor jeder Operation im Speicher des Servers und geht deshalb verloren, wenn der Server neu startet. Restore nicht.

## Änderungen auseinanderhalten

- **Immer nur ein Job.** Ein Job, der in die Gewichte schreibt oder mit ihnen misst, hält für seine gesamte Dauer eine Reservierung. Niemand steht Schlange: Ein zweiter Job wird abgelehnt.
- **Jede Zeile hat einen Besitzer.** Das Panel hält fest, welcher Tab welche Zeilen bearbeitet hat. Ein Tab kann nicht über die Zeilen eines anderen schreiben, und wenn du ihn ausschaltest, gibt er nur seine eigenen zurück.
- **Der Port des Modells ist während der Änderungen geschlossen.** Der erste Schreibzugriff fügt eine `iptables`-Regel hinzu, die andere lokale Programme von Port 8091 aussperrt. Vorher wartet der Server bis zu 90 Sekunden auf laufende Anfragen; werden sie nicht fertig, wird nichts geschrieben. Der Port öffnet sich wieder, wenn alle Gewichte mit der Datei übereinstimmen. Nur Prozesse von root kommen durch, und die Regel gilt nur für lokale Verbindungen. Sie gilt nur für Port 8091: Läuft die Engine auf einem anderen Port, können andere Programme das Modell auch während einer Änderung erreichen.

## Das Modell beim Denken lesen

| Was | Wie | Benutzt von |
|---|---|---|
| Vom Router gewählte Experten | `gdb` ermittelt die Adresse einmal pro Ladevorgang; danach wird der Speicher während der Anfrage gelesen | Weight editor |
| Zustand am Ende jeder Schicht | [`engine/layer-spy`](../../../engine/layer-spy/README.md), mit Adressen, die auf dieselbe Weise ermittelt werden | Pulse, Activation trace, Trace comparison |
| Anhalten und den Zustand ändern | Ein [Patch in der Engine](../../../engine/gufo-debugger/README.md) | Debugger |

Die ersten beiden halten die Engine für etwa eine Sekunde an, einmal pro Ladevorgang.

## Eine Änderung messen

- **Dieselben Fragen, vorher und nachher,** bei Temperatur 0 mit festem Seed.
- **Eine Zufallskontrolle:** dieselbe Änderung mit einer zufälligen Richtung oder zufälligen Experten. Bewirkt sie das Gleiche, war die Richtung nicht die Ursache.
- **Zurückgehaltene Fragen** in Validation und in der Agent sandbox. Sie wurden nicht benutzt, um die Änderung zu machen, und laufen einmal.
- **Statistik:** exakter McNemar-Test für gepaarte Antworten, Holm bei vielen Tests. Es entscheidet der Code, nicht das Modell.

## Der Käfig

Eine Agentensitzung läuft mit `systemd-run` als temporärer Benutzer, ohne Netzwerk, ohne Home-Verzeichnis und mit schreibgeschütztem System. Ein Socket führt zu einer Schleuse, die Anfragen an das Modell und eine kurze Liste von Panel-Operationen weiterleitet. Die Schleuse zählt die Änderungen, verlangt eine Hypothese und eine Vorhersage und protokolliert alles in `/var/lib/pesos-gaiola`.

## Was wo gespeichert wird

| Ort | Inhalt |
|---|---|
| `/etc/pesos-vivo/pesos-dono.chave` | Der Eigentümerschlüssel, lesbar für root |
| `/var/tmp/pesos_vivo/` | Adressen und Liste der Änderungen für jeden Ladevorgang des Modells |
| `diario.jsonl` | Log der Änderungen und Messungen |
| `edicoes/` | Im Weight editor gespeicherte Änderungen |
| `exports/` | Mit **Export to the GGUF** erstellte Kopien des Modells, je ein Ordner |
| `trace/nuvens/`, `trace/cache/` | Die Zeichnungen der Tensoren und andere Dateien, die die Trace-Tabs neu erzeugen können |
| Ein Ordner pro Tab, zum Beispiel `answer_edit/` oder `pulse/` | Was dieser Tab gespeichert hat |
| `/var/lib/pesos-gaiola/` | Logs der Agentensitzungen |

Alle Ordner in dieser Liste, die zum Projekt selbst gehören, stehen in `.gitignore`.
