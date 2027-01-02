[English](../../../docs/tabs.md) · [中文](../../zh/docs/tabs.md) · [हिन्दी](../../hi/docs/tabs.md) · [Español](../../es/docs/tabs.md) · [العربية](../../ar/docs/tabs.md) · [Hrvatski](../../hr/docs/tabs.md) · [Български](../../bg/docs/tabs.md) · [Italiano](../../it/docs/tabs.md) · **Deutsch**

# Die Tabs

Zurück zur [Dokumentation](README.md). Damit du bearbeiten kannst, lies zuerst [wer bearbeiten darf](getting-started.md#wer-bearbeiten-darf).

Im ganzen Panel kann immer nur ein Job die Gewichte benutzen. Läuft schon ein anderer, steht in der Ablehnung, welcher und seit wann.

**Prepare for editing**, oben im Panel, prüft fünf Dinge der Reihe nach: Die Gewichte sind frei, das Modell läuft, seine Tensoren liegen auf der GPU, die Gewichte sind wieder im Original und der Port ist für die anderen Programme offen. Beim ersten Schritt, der scheitert, bleibt es stehen und nennt den Grund. Jede aktive Änderung wird dabei rückgängig gemacht.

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
| [Attention heads](#eine-antwort-ansehen), [Layer translator](#eine-antwort-ansehen), [Creativity](#eine-antwort-ansehen), [Make a circuit](#eine-antwort-ansehen) | Nein, sie arbeiten an einer zweiten Kopie des Modells | Nein |
| [Answer grid](#eine-antwort-ansehen), [Expert board](#eine-antwort-ansehen), [Word circuit](#eine-antwort-ansehen), [Subjects](#das-modell-lesen) | Nein | Nein |
| [Die Tabs, die die Datei lesen](#das-modell-lesen) | Nein | Nein |
| [Fix an answer](#eine-änderung-machen) | Während der Suche | Nur wenn du lädst, was er gespeichert hat |
| [Compare and repair](#eine-änderung-machen) | Wenn du kopierst | Ja, bis du es rückgängig machst |
| [Damage map](#eine-änderung-messen), [Effect test](#eine-änderung-messen), [Edit strength](#eine-änderung-messen), [Two edits together](#eine-änderung-messen), [Tensors behind the effect](#eine-änderung-messen), [Restore by layer](#eine-änderung-messen) | Während der Messung | Nein |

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
- **Export to the GGUF:** schreibt die Änderung in eine Modelldatei, an die Stelle jedes bearbeiteten Tensors. Wähle eine neue Kopie, eine bereits exportierte Kopie oder die geladene Datei selbst. Im letzten Fall bleibt der bisherige Inhalt der Datei als gespeicherte Änderung erhalten, damit du zurückkannst. Eine neue Kopie braucht so viel Speicherplatz wie das Modell. Schalte **Persistent edits** aus, bevor du eine exportierte Datei lädst, sonst wird die Änderung zweimal angewendet. Mit Qwen4 wurde nur die neue Kopie ausprobiert: In Gufo geöffnet, gab sie dieselben Antworten wie das bearbeitete Modell im Speicher.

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

**Save edit**, unter dem Ergebnis, legt die Änderung in der Liste des Weight editor ab, mit der Stärke aus der Suche oder einer anderen von 0,25 bis 8. Das geladene Modell bleibt unberührt.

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

## Eine Antwort ansehen

Die Frage, die du oben im Panel eingibst, gilt für alle diese Tabs.

- **Answer grid:** Jede Spalte ist ein Wort der Antwort und jede Zeile eine Schicht. Die Farbe ist die Wahrscheinlichkeit des ausgegebenen Wortes.
- **Expert board:** die Experten, die bei jedem Wort zum Einsatz kamen, Schicht für Schicht. Klick einen an, um zu sehen, bei welchen anderen Wörtern er gearbeitet hat.
- **Word circuit:** für ein Wort, welche Schichten darauf hingewirkt haben und welche auf die zweite Möglichkeit.
- **Attention heads:** Schreib einen Satz und klick auf **Scan**. Wähle einen Kopf, um zu sehen, was er liest, und miss dann die Antwort ohne ihn. Seine Zahl sagt nur etwas aus im Vergleich mit den anderen Köpfen derselben Schicht, die ebenfalls gemessen werden.
- **Layer translator:** Trainiere die Übersetzer einmal, in der Karte **Prepare**. Schreib dann einen Satz und sieh dir an, auf welches nächste Wort jede Schicht hindeutet.
- **Creativity:** Das Modell löst ein Umfüllrätsel mit Wasserkrügen, mit und ohne einen Schub, der nachlässt, während es zufriedener wird.
- **Make a circuit:** Wähle die Gefühle, die antreiben, bremsen und begleiten, und was jedes Ereignis bringt. Das Diagramm zeigt, wie lange die Schleife lebt, bevor du sie ausführst. Die fertigen Rezepte sind auf Portugiesisch.

Die letzten vier benutzen eine zweite Kopie des Modells auf der [Capture-Engine](../../../engine/gufo-capture/README.md).

## Das Modell lesen

- **Subjects:** welche Experten an welchem Thema arbeiten. Das Modell schreibt 300 kurze Texte und ist deshalb etwa 44 Minuten beschäftigt.
- **Layer tracks:** die Messwerte, die du schon hast, eine Spur pro Schicht.
- **Twin layers:** Experten, die sich in benachbarten Schichten entsprechen.
- **Weight shapes:** jeder Tensor als Punktwolke. Die Karte des ganzen Modells zeichnet `cli.py weight_shapes_calcular`.
- **MoE scanner:** durchsucht jeden Experten in der Datei und zeigt die auffälligen.
- **Tensor map:** was sich bearbeiten lässt, was bearbeitet ist und warum der Rest nicht geht. **Check against the file** vergleicht die Bytes.
- **Model inspection:** Vokabular, Metadaten und Tensoren jeder GGUF-Datei und der Unterschied zwischen zweien davon.
- **3D architecture:** jedes Teil des Modells, in seiner Schicht gezeichnet: Experten, Köpfe, Router, Speicher. Der Tab liest nur den Kopf der Datei. Die Farbe zeigt, was die anderen Tabs an derselben Datei schon gemessen haben, und ein Klick zeigt die Zahlen.
- **Fine-tune changes:** was ein Finetuning auf Hugging Face an seinem Basismodell geändert hat, Teil für Teil und Schicht für Schicht, ohne eines der beiden herunterzuladen. Der Tab liest aus dem Internet und lässt das geladene Modell in Ruhe. Dasselbe Programm gibt es auch einzeln: [finetune-diff](https://github.com/Aero-by-AI/finetune-diff).
- **Model manual:** der Weg eines Tokens durch das Modell, in der Reihenfolge, in der die Engine ihn berechnet.
- **Part cards:** was jede Tensorart tut. Eine Karte, die das Modell geschrieben hat, bleibt ein Entwurf, bis du sie freigibst.
- **Trail map:** wie lange sich jeder Zustandskopf tendenziell erinnert, allein aus den Gewichten. Das ist eine Tendenz, keine gemessene Dauer.
- **Word set:** ob eine Gruppe von Wörtern für das Modell ein Thema bildet.
- **Coordinates and words:** die Wörter, für die jede Koordinate des Zustands steht. Es zählen nur die, die besser sind als eine Zufallsziehung.
- **Extra input (PLE):** was die zusätzliche Eingabetabelle einem Wort mitgibt, bei Modellen, die eine haben.
- **Words and experts:** von einem Wort zu seinen Experten und zurück. Führe zuerst den MoE scanner aus.

Außer Subjects, Tensor map und Fine-tune changes lesen diese Tabs die Datei auf der Festplatte und lassen das laufende Modell in Ruhe.

## Eine Änderung machen

- **Fix an answer:** Schreib die Frage, die das Modell falsch beantwortet, und die richtige Antwort, andere Formulierungen derselben Frage und was nicht schlechter werden darf. Der Tab sucht, verkleinert und testet die Änderung und speichert sie. Wenn nichts besteht, sagt er, warum. Im Modell bleibt nichts eingeschaltet.
- **Compare and repair:** Wähle die gute Datei und die geänderte. Der Vergleich liest nur die Festplatte. Kopiere dann die gewünschten Tensoren in das geladene Modell, miss, und mach es rückgängig, wenn es nicht geholfen hat.

## Eine Änderung messen

Jeder dieser Tabs geht von den Originalgewichten aus und setzt sie am Ende wieder ein.

- **Damage map:** macht einen Tensor nach dem anderen kaputt und stellt eine Reihe von Fragen. Du siehst, wo das Modell versagt und ob dein Schnelltest es bemerkt hätte. **Stop** und **Continue** behalten, was schon gemessen wurde.
- **Effect test:** skaliert bis zu 6 Tensoren, vergleicht sie mit zufälligen Geschwistern und findet heraus, auf welche Tensorarten deine Engine reagiert.
- **Edit strength:** die kleinste Stärke, die ausreicht. Die eine Hälfte der Fragen wählt sie aus, die andere bestätigt sie.
- **Two edits together:** jede allein, dann beide, in beiden Reihenfolgen.
- **Tensors behind the effect:** schaltet immer wieder Hälften einer Änderung ab, bis nur noch übrig ist, was die Wirkung braucht. Der Tab kann auch die Frage eines fehlschlagenden Falls kürzen.
- **Restore by layer:** setzt bei eingeschalteter Änderung den ursprünglichen Zustand Schicht für Schicht wieder ein, um zu sehen, wo die Wirkung durchläuft. Gemessen wird nur das erste Wort der Antwort, und der Tab braucht die [Engine des Debuggers](../../../engine/gufo-debugger/README.md).
- **Timeline:** jeder Schreibzugriff auf die Gewichte, der Reihe nach.

**Was auf einem echten Modell gelaufen ist,** steht unter [Aktueller Stand](../README.md#aktueller-stand).
