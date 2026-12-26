[English](../../../docs/tabs.md) · [中文](../../zh/docs/tabs.md) · [हिन्दी](../../hi/docs/tabs.md) · [Español](../../es/docs/tabs.md) · [العربية](../../ar/docs/tabs.md) · [Hrvatski](../../hr/docs/tabs.md) · [Български](../../bg/docs/tabs.md) · [Italiano](../../it/docs/tabs.md) · **Deutsch**

# Die Tabs

Zurück zur [Dokumentation](README.md). Damit du bearbeiten kannst, lies zuerst [wer bearbeiten darf](getting-started.md#wer-bearbeiten-darf).

Im ganzen Panel kann immer nur ein Job die Gewichte benutzen. Läuft schon ein anderer, steht in der Ablehnung, welcher und seit wann.

| Tab | Ändert er die Gewichte? | Bleibt es danach eingeschaltet? |
|---|---|---|
| [Weight editor](#weight-editor) | Ja | Ja, bis du es rückgängig machst |
| [Targeted answer edit](#targeted-answer-edit) | Ja | Solange der Schalter an ist |
| [Steering directions](#steering-directions) | Ja | Solange der Schalter an ist |
| [Expert pruning](#expert-pruning) | Ja | Solange der Schalter an ist |
| [Edit presets](#edit-presets) | Ja | Solange der Schalter an ist |
| [Persistent edits](#persistent-edits) | Nach einem Neuladen | Ja |
| [Pulse](#pulse) | Während der Suche | Nein |
| [Validation](#validation) | Während des Urteils | Nein |
| [Outlier scan](#outlier-scan) | Während des Tests | Nein |
| [State map](#state-map) | Während der Messung | Nein |
| [Tensor names](#tensor-names) | Während der Messung | Nein |
| [Partial load](#partial-load) | Füllt oder leert ein Skelett | Ja |
| [Debugger](#debugger) | Nein, er ändert den Zustand einer einzelnen Antwort | Nein |
| [Activation trace](#activation-trace) | Nur beim Vergleich einer Änderung mit dem Original | Deine Änderung wird wieder eingesetzt |
| [Trace comparison](#trace-comparison) | Nein | Nein |
| [Agent sandbox](#agent-sandbox) | Während des Tests | Nein |

Noch nicht alle Tabs sind mit Qwen4 gelaufen: Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load und die Agent sandbox wurden mit einem früheren Modell gebaut und gemessen. Siehe [Grenzen](../README.md#grenzen).

Einige eingebaute Fragen sind auf Portugiesisch, weil die Messungen vom genauen Wortlaut abhängen. Eigene Fragen kannst du in jeder Sprache schreiben.

## Weight editor

Der Gewichtseditor: Hier siehst und änderst du die Zahlen jedes Tensors, den das Panel erreicht.

1. Filtere die Liste nach Namen und wähle einen Tensor. **Image** zeigt die ganze Matrix, **Numbers** zeigt eine Zeile.
2. Wähle eine Operation (multiplizieren, auf einen Wert setzen, addieren, Rauschen) und wo sie gilt: Zeile, Block, ganzer Tensor oder Suchtreffer.
3. Klick auf **Apply** und stell dann unter **Test on the model** eine Frage.

Außerdem hier:

- **Search:** findet Werte nach Größe oder Bereich; mit **Next search** grenzt du weiter ein. **Changed** findet, was von der Datei abweicht.
- **Turn off this expert** und **Copy another one here** schalten in Experten-Tensoren einen Experten ab oder kopieren einen anderen an seine Stelle.
- **Activation of the last question:** die Experten, die bei der Frage zum Einsatz kamen, eine Zeile pro Schicht.
- **Concepts:** Gib Sätze zu einem Thema und Sätze zu anderen Dingen ein. Das Tool findet die Experten, die nur bei dem Thema zum Einsatz kommen, und lässt dich sie skalieren.
- **Save current edit:** speichert die Differenz zur Datei, damit du sie später laden kannst. Eine Änderung lässt sich nur auf dem Modell laden, auf dem sie entstanden ist.

## Targeted answer edit

Gezielte Antwortänderung: Das Modell soll auf eine bestimmte Frage eine andere Antwort geben.

1. Schreib die Frage und die neue Antwort und klick auf **Swap**. Am besten klappt es mit Antworten aus einem Wort. Es dauert etwa anderthalb Minuten pro Teilstück des neuen Wortes.
2. Mit dem Schalter **On** schaltest du es ein oder aus.
3. **Ask** vergleicht eine beliebige Frage mit und ohne die Swaps.
4. Das Kontrollset zeigt, welche anderen Antworten sich verschoben haben.

Bearbeitet werden Zeilen der Ausgabematrix. Siehe das [ausgearbeitete Beispiel](../../../examples/answer-swap/README.md).

## Steering directions

Steuerrichtungen: ein Wort nur in einer bestimmten Art von Situation fördern, zum Beispiel „wenn eine Antwort auf Englisch verlangt wird“.

1. Gib dem Bereich einen Namen. Schreib die Formulierung, die eine Frage in den Bereich bringt, und die, die sie draußen lässt.
2. Gib das Wort an, das gefördert werden soll. Es muss ein einzelnes Token sein.
3. Gib mindestens 4 Fragen an; 8 funktionieren gut. Jede braucht etwa 3 Minuten Messzeit.
4. Klick auf **Map area**, benutze dann den Schalter des Bereichs und teste ihn mit neuen Fragen.

Swaps und Bereiche können nicht gleichzeitig eingeschaltet sein.

## Pulse

Die kleinste Änderung finden, die das Modell zu einer vorgegebenen Antwort bringt, und bei der Suche zusehen.

1. **Question** und **Right answer:** die Frage und die richtige Antwort. Beginn mit den Wörtern, die das Modell heute benutzt, und ändere nur die Stelle, an der es falsch abbiegt.
2. **Right when it says** und **Wrong when it says:** ein paar Wörter, durch Kommas getrennt, an denen eine richtige oder falsche Antwort zu erkennen ist. Eines genügt. Ohne sie prüft nichts die geschriebene Antwort.
3. **Also check:** bis zu 14 Fragen, eine pro Zeile, die nicht kaputtgehen dürfen. Nach `|` stehen die Wörter einer richtigen Antwort und nach einem weiteren `|` die einer falschen:
   ```
   What is the capital of Australia? | Canberra | Sydney
   ```
4. **Walk** liest nur. Es zeigt die Wahrscheinlichkeit jedes Wortes und wo das Modell vom Weg abkommt.
5. **Pulse** sucht, vergleicht das Ergebnis mit Zufallskontrollen und stellt die Gewichte wieder her.

Das Ergebnis wird als Fall gespeichert. **Start from** beginnt eine neue Suche, die auf einem gespeicherten Fall aufbaut. Wie du eine gute Frage auswählst, steht in den [16 Regeln](minimal-edit-rules.md).

Nur Qwen4 auf Gufo.

## Validation

Validierung: Über eine Änderung urteilt nicht, wer sie gemacht hat, sondern gewöhnlicher Code.

1. Wähle einen Swap oder einen Bereich.
2. Füll drei Listen aus: Fragen, die sich ändern müssen, ähnliche, die sich nicht ändern dürfen, und allgemeine, die sich nicht ändern dürfen.
3. Leg die Grenzwerte fest. Standardmäßig müssen sich mindestens 90% der Zielfragen ändern und dürfen sich höchstens 5% jeder anderen Liste ändern.
4. Klick auf **Judge**.

Drei von je 10 Fragen werden zurückgehalten. Sie laufen nur, wenn die anderen bestehen, und nur einmal. Für ein neues Urteil musst du neue schreiben.

## Edit presets

Veröffentlichte Änderungen mit einem Klick, jede gegen das Original und gegen eine zufällige Richtung gemessen.

Das einzige mitgelieferte Preset wurde für ein früheres Modell mit 48 Schichten gemacht. Es bearbeitet die Schichten 44 und 45 und passt deshalb nicht zu Qwen4-35B-A3B, das 40 hat. Eigene Presets trägst du in `RECEITAS` in `tabs.py` ein.

## Expert pruning

Experten-Pruning: ganze Teile des Modells abschalten und den Schnitt nur behalten, solange Rechenaufgaben richtig gelöst werden.

Es wird kein Profil mitgeliefert. [`experiments/pruning_search.py`](../../../experiments/pruning_search.py) sucht auf deinem Modell danach und schreibt `experiments/corte2.json`, das der Tab liest. Das Skript braucht den Eigentümerschlüssel und läuft lange.

## Persistent edits

Dauerhafte Änderungen: Beim Neuladen des Modells gehen Änderungen verloren. Hak hier Swaps, Bereiche, Presets oder ein Pruning-Profil an und schalte den Tab ein, dann setzt das Panel sie nach jedem Laden wieder ein. Standardmäßig aus. Änderungen, die du von Hand im Weight editor gemacht hast, stehen nicht in der Liste: Die musst du speichern und laden.

## Outlier scan

Ausreißersuche: Matrizen finden, bei denen sich eine Änderung lohnt.

1. **Measure the intact model** misst das unveränderte Modell an den Fragen, damit du weißt, wo es scheitert.
2. **Scan the weights** liest die Datei, nicht das Modell, und markiert Matrizen, in denen eine Richtung heraussticht.
3. **Test** prüft einen Kandidaten. Es entfernt diese Richtung und vergleicht mit einer zufälligen.
4. Benenne ihn nach dem gemessenen Effekt.

Eigene Fragen schreibst du als `[group] question => correct number`.

## State map

Zustandskarte: Jede gemessene Frage ist ein Punkt. Punkte, die nah beieinanderliegen, stehen für ähnliche Zustände des Modells. Klick einen an, um seine Nachbarn zu sehen oder seine Antwort auszutauschen. Die Karte füllt sich, während du Targeted answer edit und Steering directions benutzt.

## Tensor names

Tensornamen: Jede Tensorart bekommt einen lesbaren Namen, je nachdem, was kaputtgeht, wenn man sie auf null setzt. **Measure and name by the rules** benutzt feste Regeln; **Let the model name the missing ones** fragt das Modell. Ein Name, den du selbst eintippst, wird nie ersetzt. Solange der Tab läuft, kommen andere Programme nicht an das Modell heran.

## Partial load

Teilweises Laden: festlegen, wie viel vom Modell im VRAM bleibt, sehen, welche Experten es benutzt, oder mit einer fast leeren Kopie starten und nur einen Teil der Gewichte hineinholen. Dazu gibt es [eine eigene Anleitung](partial-load.md).

## Debugger

Das Modell an einer Schicht anhalten, mitten in einem Wort.

1. Schreib eine Frage und klick die Schichten an, an denen angehalten werden soll. Du kannst während der Antwort welche hinzufügen oder entfernen.
2. **Run** startet. Beim Anhalten erscheint der Zustand dieser Schicht.
3. Multipliziere ihn, setze ihn auf null, ändere einen Wert oder kopiere ihn von einem Haltepunkt und füge ihn an einem anderen ein. **Undo** bringt das Original zurück.
4. **Next layer** führt eine weitere Schicht aus. **Continue** läuft bis zum nächsten Haltepunkt.

Am Ende siehst du die Antwort mit Haltepunkten neben der ohne. Der Tab braucht eine [gepatchte Engine](../../../engine/gufo-debugger/README.md), ohne MTP.

## Activation trace

Aktivierungsverlauf: eine Frage stellen und jedem Wort durch die Schichten folgen.

1. Schreib die Frage und klick auf **Ask**. Jedes Wort wird zu einer Linie von der ersten bis zur letzten Schicht, während das Modell antwortet.
2. Klick ein Wort an und beweg den Schichtregler, oder drück ▶. Du siehst, was das Modell sagen würde, wenn es an dieser Schicht aufhörte, wann das endgültige Wort auftaucht und welche Experten es benutzt hat.
3. **See what decided** misst, was jede Schicht zu einem Wort beigetragen hat.
4. Ist eine Änderung aktiv, zeigt **Compare with the original**, welche Schichten sie verändert hat, und **Run until the change** hält beim ersten Wort und der ersten Schicht an, bei denen sich die Experten unterscheiden. Beide nehmen die Änderung kurz heraus und setzen sie wieder ein.

Nur Qwen4 auf Gufo. Der Tab braucht `gdb`, einen C-Compiler und `systemd`. Jeder Schritt wird wiederholt, bis alle Schichten erfasst sind, deshalb ist er langsamer als eine normale Antwort. Die Buttons in den Schritten 3 und 4 bestehen ihre Tests mit einem simulierten Modell, aber mit dem echten hat diese Kopie sie noch nicht ausgeführt.

## Trace comparison

Verlaufsvergleich: dieselben Wörter, gezeichnet über die Tensoren. Jede Wolke ist ein Tensor in einer Schicht, und jeder Punkt ist eine Zeile oder ein Experte, wenn du den Router auswählst.

1. Wähle eine Tensorart. Beim ersten Mal werden die Wolken im Hintergrund aus der GGUF-Datei gezeichnet.
2. Stell mit **Ask** eine Frage. Die Linie zeigt den Weg eines Wortes von Schicht zu Schicht, und die gelben Punkte sind die Zeilen, die es am stärksten aktiviert.
3. **Open in the editor** springt zu diesem Tensor.

## Agent sandbox

Agenten-Sandbox: Ein Modell schlägt Änderungen an sich selbst vor, während gewöhnlicher Code misst und entscheidet.

1. **Calibrate** findet für jede Aufgabe den Schwierigkeitsgrad, bei dem das Modell etwa die Hälfte richtig hat. **Measure the original** legt die Baseline fest.
2. **Prepare sealed set** und **Run controls** bereiten das versiegelte Set vor und führen die Kontrollen aus. Die versiegelten Fragen bekommt der Agent nie zu sehen.
3. **Start conversation** öffnet eine Sitzung im Käfig, mit Zeitlimit. Der Agent hat kein Netzwerk und keinen Zugriff auf deine Dateien, nur eine Schleuse zum Modell und zu den Gewichten.
4. Jede Änderung braucht vorher eine Hypothese und eine Vorhersage. Der Code wendet sie an, misst sie, stellt die Gewichte wieder her und bewertet die Vorhersage.
5. **Confirm on sealed set** fällt das endgültige Urteil über eine Änderung.

Mit **Triage** kannst du auch eine eigene Änderung testen, oder du startest die blinde Suche. **Try to break out of the cage** prüft die Isolation auf deinem Rechner. Bisher hat keine Änderung den versiegelten Test bestanden.
