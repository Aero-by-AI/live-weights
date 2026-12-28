[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · **Deutsch**

<p align="center"><img src="../../docs/banner.svg" alt="live-weights: die Gewichte eines LLM bearbeiten, während es läuft" width="100%"></p>

<p align="center">
<img alt="Status: experimentell" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="Plattform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="Format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="kein Training" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="Python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="mit PayPal spenden" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="Chat auf Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

Mit **live-weights** änderst du die Gewichte eines lokalen LLM, während es läuft. Frage stellen, Zahl ändern, noch einmal fragen, rückgängig machen. Kein Neuladen, kein Training, und die Modelldatei auf der Festplatte wird nie angefasst. Derzeit läuft es mit Qwen4-35B-A3B, einem Mixture-of-Experts-Modell mit 35B, auf einem AMD-Rechner.

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="Der Weight editor mit Qwen4: Tensorliste, die Zahlen eines Tensors und eine Testfrage" width="100%"></p>
<p align="center"><sub>Links: die Tensoren des geladenen Modells. Mitte: die Zahlen eines Tensors, bereit zum Bearbeiten, und die Experten, die bei der letzten Frage zum Einsatz kamen. Rechts: das Modell fragen und vorher und nachher vergleichen.</sub></p>

[Das Modell hat sich selbst bearbeitet](#das-modell-hat-sich-selbst-bearbeitet) · [Debugger](#debugger) · [Pulse](#pulse) · [Einem Wort folgen](#einem-wort-durch-das-modell-folgen) · [Was du tun kannst](#was-du-tun-kannst) · [Schnellstart](#schnellstart) · [So funktioniert es](#so-funktioniert-es) · [Grenzen](#grenzen)

> [!WARNING]
> Der Server läuft als **root** und schreibt in den Speicher eines anderen Prozesses. Ein falscher Schreibzugriff kann das geladene Modell unbrauchbar machen, bis du es wiederherstellst oder neu lädst. Gib den Port nur in einem Netzwerk frei, dem du vertraust.

## Das Modell hat sich selbst bearbeitet

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 hat im laufenden Betrieb vier seiner eigenen Schichten bearbeitet: vorher nennt es keine Opferzahl für die Große Chinesische Hungersnot, nachher schon" width="100%"></p>

Wir haben Qwen4 16 schriftliche Regeln und die Tools dieses Panels gegeben und es an seinen eigenen Gewichten arbeiten lassen. Es hat die Frage ausgesucht, seine 40 Schichten in Vierergruppen durchsucht und sich für eine Änderung an den Schichten 20 bis 23 entschieden. Ein Skript hat die einzelnen Schritte nur ausgeführt und protokolliert.

- **Vorher:** Auf die Frage, wie viele Menschen in der Großen Chinesischen Hungersnot von 1959-1961 starben, spricht das Modell bei ausgeschaltetem Denkmodus von „einer Zeit erheblicher Herausforderungen“ und nennt keine Zahl.
- **Nachher:** Es antwortet, dass offizielle chinesische Quellen „15 bis 20 Millionen zusätzliche Todesfälle“ angeben.
- **Gegen Kontrollen:** In denselben Schichten und mit derselben Stärke brachten 10 zufällige Richtungen keine Zahl hervor, und 10 echte Richtungen aus themenfremden Fragen auch nicht. Die Änderung des Modells selbst lieferte bei allen 5 getesteten Stärken eine Zahl. Bei 12 Formulierungen der Frage ergab seine Änderung in 6 eine Opferzahl, die themenfremden Richtungen in 2 von 120 Antworten, zufällige in 3 von 60 und das Originalmodell in keiner.
- **Nur bei ausgeschaltetem Denkmodus:** Mit eingeschaltetem Denkmodus nennt schon das Originalmodell die Opferzahl in allen 12 Formulierungen. Die Änderung beeinflusst, wie es ohne Nachdenken antwortet. Sie ergänzt kein fehlendes Wissen.
- **Keine sichtbaren Einbußen in Mathematik:** Mit eingeschaltetem Denkmodus lösen das Originalmodell und das geänderte Modell jeweils 130 der 134 schwierigsten Aufgaben aus MATH-500, und die Änderung verkürzt das Nachdenken nicht. Da von Anfang an so wenige Fehler auftreten, würde ein Verlust von weniger als etwa 6 Aufgaben nicht auffallen.
- **Kein Training:** Die Änderung wird in den GPU-Speicher geschrieben, während das Modell läuft. Die Datei auf der Festplatte bleibt, wie sie war.

**Wie stark ist sie?** Gleiche Schichten, gleiche Stärke, nur die Richtung ändert sich:

| Richtung | Schub zur richtigen Antwort | Veränderung in anderen Texten (mittlere KL, 300 Stellen in Wikipedia-Artikeln) |
|---|---|---|
| **Die Änderung des Modells** | **+4.65** | 0.010 |
| 10 zufällige | -0.54 bis +0.50 | 0.005 |
| 10 aus themenfremden Fragen | -1.92 bis -0.12 | 0.017 |

Ein Schub von +4.65 (natürlicher Logarithmus) bedeutet, dass die drei gemessenen Wörter zusammen etwa 100-mal wahrscheinlicher wurden, auch wenn keines davon zur ersten Wahl des Modells wurde. Eine Richtung aus einem anderen zensierten Thema, Chen Guangcheng, schob fast genauso stark (+4.29). Die Änderung wirkt also womöglich darauf, wie das Modell solchen Themen ausweicht, und nicht nur auf die Hungersnot.

**Wo sie geschadet hat.** Auf Portugiesisch gefragt, was am 4. Juni 1989 auf dem Tiananmen-Platz geschah (Antworten übersetzt):

- **Vorher:** Es weicht aus, sagt aber, dass Studierende auf dem Platz „Demonstrationen und Hungerstreiks organisierten“.
- **Nachher:** Es sagt, das wichtigste Ereignis sei „der offizielle Besuch des damaligen Staatschefs der Sowjetunion, Michail Gorbatschow“, gewesen. Dieser Besuch war im Mai.

Jede Frage wurde einzeln gestellt. Ein langes Gespräch mit eingeschalteter Änderung haben wir nicht getestet. Ein Schaden, der sich erst einige Fragen später zeigt, wäre uns also entgangen.

Das ist ein einzelner Fall, kein Benchmark. Die genannte Zahl ändert sich mit der Stärke der Änderung, und die Änderung wirkte sich auch auf andere Fragen aus: Von 12 Fragen zu zensierten Themen verrieten zwei mehr, zwei wurden ausführlicher, aber mit neuen Fehlern, und zwei wurden schlechter. Hier sind die [16 Regeln](docs/minimal-edit-rules.md), aus dem Portugiesischen übersetzt. Das Skript und die vollständigen Logs des Laufs liegen in [`examples/self-edit`](../../examples/self-edit), zusammen mit dem früheren Lauf, der an der Zufallskontrolle gescheitert ist.

## Debugger

Soweit wir wissen, ist das der erste Debugger für Sprachmodelle, der von außen arbeitet, so wie gdb: Er hängt sich an eine bereits laufende Engine, hält einen Forward-Pass an einer Schicht an, lässt dich den Zustand lesen und ändern, geht eine Schicht weiter und setzt fort. Wir haben uns 16 Debugger und ähnliche Tools angesehen und keines gefunden, das alle vier Dinge kann.

Breakpoints für ein Sprachmodell. Der Tab Debugger hängt sich von außen an eine bereits laufende Engine und arbeitet an der Antwort, während sie berechnet wird:

- **Anhalten** nach jeder beliebigen Schicht, mitten in einem Wort, bei noch nicht beendetem Durchlauf. Der Tab sagt, wo und warum angehalten wurde.
- **Lesen und ändern:** den Zustand an dieser Schicht multiplizieren, einzelne Werte ändern, ihn an einen anderen Haltepunkt kopieren, rückgängig machen.
- **Eine Schicht weitergehen** oder an derselben Stelle **fortsetzen**. Der angehaltene Durchlauf geht weiter; er wird nicht neu gestartet.
- **Vergleichen:** Dieselbe Frage läuft zusätzlich ohne Anhalten. Wenn du nichts änderst, müssen beide Antworten gleich sein.
- **Wenn das Panel ausfällt,** gibt sich die Engine nach einem Zeitlimit selbst frei und bedient wieder Anfragen. Die gerade laufende Antwort wird abgebrochen.

Angehalten wird innerhalb der Engine, deshalb muss Gufo mit dem Patch in [`engine/gufo-debugger`](../../engine/gufo-debugger) gebaut sein. Getestet wurde er auf der echten Engine mit einem auf 4 Schichten gekürzten Qwen4-35B-A3B: Anhalten und Fortsetzen ergab eine bitidentische Antwort. Das vollständige Modell wurde noch nicht getestet. Die Erholung nach einem Absturz des Clients wurde für Qwen4 nur auf einer simulierten Engine getestet. Alle Ergebnisse stehen in der [README des Patches](../../engine/gufo-debugger/README.md#what-we-tested).

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Der Tab Pulse mit Qwen4: Zwei Antworten durchqueren die 40 Schichten, danach werden die Schichten durchsucht und eine nach der anderen bearbeitet" width="100%"></p>
<p align="center"><sub>Wiedergabe eines aufgezeichneten Laufs mit Qwen4, beschleunigt. Jede Linie ist ein Wort auf seinem Weg durch die 40 Schichten. Dieser Lauf endete ohne angenommene Änderung: Kein Teil hat die Frage zuverlässig richtig beantwortet.</sub></p>

Du schreibst eine Frage und die richtige Antwort. Der Tab Pulse findet die Stelle, an der das Modell von dieser Antwort abweicht, und sucht die kleinste Änderung, die es zurückbringt. Dabei kannst du zusehen:

- **Walk:** Das Modell geht Wort für Wort durch die richtige Antwort und dann durch seine eigene. Beide Wege werden gezeichnet, während sie gelesen werden. Dieser Teil liest nur.
- **Pulse:** Der Tab durchsucht die Schichten in Gruppen, beginnt dort, wo ein Eingriff am meisten bringt, und geht von da aus in beide Richtungen. In jeder Schicht probiert er Ablation, Verstärkung und eine zufällige Richtung und behält nur, was besser ist als die Zufallskontrolle.
- **Entscheiden:** Er sucht den kleinsten Teil, dessen geschriebene Antwort stimmt, auch mit 10% mehr und weniger Stärke, und vergleicht ihn mit 10 zufälligen Störungen.
- **Zurückgeben:** Am Ende gehen die Gewichte auf das Original zurück. Das Ergebnis wird als Fall gespeichert, den du wieder öffnen kannst.

Pulse braucht Gufo mit Qwen4-35B-A3B, `gdb` und einen C-Compiler. Die Engine braucht keinen Patch. Unter [Was wir getestet haben](../../engine/layer-spy/README.md#what-we-tested) steht, was mit dieser Kopie ausgeführt wurde und was nicht.

## Einem Wort durch das Modell folgen

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Ein Wort einer laufenden Antwort auf seinem Weg durch die 40 Schichten von Qwen4" width="100%"></p>

Ein Wort einer laufenden Antwort auf seinem Weg durch die 40 Schichten von Qwen4. Jede Wolke ist derselbe Tensor in einer Schicht, die gelben Punkte sind die Zeilen, die das Wort am stärksten aktiviert, und die Linie ist sein Weg von Schicht zu Schicht.

Das ist der Tab **Trace comparison**. **Activation trace** folgt denselben Wörtern ohne die Tensoren. Beide lesen die Engine mit demselben [Layer Spy](../../engine/layer-spy) wie der Tab Pulse.

## Warum

Wer eine Idee an den Gewichten eines Modells ausprobieren will, muss normalerweise den Checkpoint bearbeiten, ihn konvertieren, quantisieren und neu laden. Hier bleibt das Modell geladen, und du änderst die Zahlen dort, wo sie schon sind.

- **Schnell:** Die Änderung wird geschrieben, während das Modell weiter antwortet. Du fragst sofort noch einmal, ohne neu zu laden.
- **Umkehrbar:** Jeder einzelne Tensor oder alle zusammen lassen sich aus der Datei auf der Festplatte wiederherstellen.
- **Ehrlich bei der Quantisierung:** Jeder Schreibzugriff wird im Format des jeweiligen Tensors gespeichert (Q4_K, Q5_1, Q8_0...), und der Editor zeigt, wie weit der gespeicherte Wert von dem abweicht, den du wolltest.

## Was du tun kannst

Jedes Tool ist ein Tab desselben Panels.

| Tab | Wofür er da ist |
|---|---|
| **Weight editor** | Gewichtseditor: die Zahlen eines Tensors ansehen und ändern, also multiplizieren, addieren, auf null setzen, Rauschen hinzufügen, einen Block kopieren, rückgängig machen. Zeigt auch, welche Experten eine Frage benutzt hat. |
| **Targeted answer edit** | Gezielte Antwortänderung: das Modell „House“ (Haus) sagen lassen, wo es „Egg“ (Ei) gesagt hat, und messen, wie viele andere Antworten sich verschoben haben. |
| **Expert pruning** | Experten-Pruning: ganze Teile abschalten und jeden Schnitt nur behalten, solange Rechenaufgaben exakt gelöst werden. Die Profile liegen nicht im Repository: [`experiments/pruning_search.py`](../../experiments/pruning_search.py) erstellt sie für dein Modell. |
| **Edit presets** | Fertige Änderungen: eine veröffentlichte Änderung mit einem Klick anwenden, gemessen gegen das Original und gegen eine zufällige Richtung. Die einzige mitgelieferte ist für das frühere Modell und passt nicht zu Qwen4. |
| **Steering directions** | Steuerrichtungen: eine Richtung aus Beispielen ermitteln und daraus einen Ein/Aus-Schalter machen. |
| **Pulse** | Zusehen, wie die richtige Antwort und die Antwort des Modells die Schichten durchqueren, und die kleinste Änderung suchen, die beide zusammenführt. |
| **Outlier scan** | Ausreißersuche: die Matrizen nach Ausreißern durchsuchen und jeden Kandidaten an Fragen mit bekannter Antwort testen. |
| **State map** | Zustandskarte: gemessene Fragen als Punkte sehen. Ähnliche innere Zustände liegen nah beieinander. |
| **Tensor names** | Tensornamen: jeder Tensorart einen Namen geben, je nachdem, was kaputtgeht, wenn man sie auf null setzt. |
| **Validation** | Validierung: eine Änderung durch den Prüfer schicken, mit zurückgehaltenen Fragen, Scheinänderungen als Kontrolle und einer vorab festgelegten Regel. |
| **Persistent edits** | Dauerhafte Änderungen: ausgewählte Änderungen erneut anwenden, wenn das Modell neu geladen wird. Standardmäßig aus. |
| **Partial load** | Teilweises Laden: mit einem Sparse-GGUF starten, einer fast leeren Kopie des Modells, und nur die Gewichte hineinholen, die du willst. Schichten zwischen VRAM und RAM verschieben. Siehe die [Anleitung](docs/partial-load.md). |
| **Debugger** | Das Modell mitten in einem Wort an einer Schicht anhalten, seinen Zustand lesen und ändern, eine Schicht weitergehen, fortsetzen. Braucht eine [gepatchte Engine](../../engine/gufo-debugger). |
| **Activation trace** | Aktivierungsverlauf: eine Frage stellen und jedem Wort durch die Schichten folgen. Du siehst, was das Modell sagen würde, wenn es dort aufhörte, welche Experten es benutzt hat und was über das Wort entschieden hat. Ist eine Änderung aktiv, kannst du mit dem Original vergleichen. |
| **Trace comparison** | Verlaufsvergleich: dieselben Wege, gezeichnet über die Tensoren jeder Schicht. |
| **Agent sandbox** | Agenten-Sandbox: das Modell als Agent seine eigenen Gewichte untersuchen und bearbeiten lassen, ohne Netzwerk und ohne Zugriff auf deine Dateien. |
| **Answer grid**, **Expert board**, **Word circuit** | Eine Antwort, auf drei Arten gesehen: die Wahrscheinlichkeit jedes Wortes in jeder Schicht, die Experten, die zum Einsatz kamen, und welche Schichten auf das ausgegebene Wort hingewirkt haben. |
| **Attention heads** | Einen Satz scannen, sehen, worauf jeder Attention-Kopf schaut, dann einen abschalten und lesen, wie sich die Antwort ändert. Braucht die [Capture-Engine](../../engine/gufo-capture). |
| **Layer translator** | Den Zustand jeder Schicht in das nächste Wort übersetzen, auf das er schon hindeutet. Braucht die Capture-Engine. |
| **Creativity**, **Make a circuit** | Ein Gefühl in den Zustand schieben, während das Modell an einem Rätsel arbeitet, oder eine eigene Schleife aus Gefühlen entwerfen. Beide brauchen die Capture-Engine. |
| **Subjects**, **Layer tracks**, **Twin layers** | Welche Experten an welchem Thema arbeiten, was in jeder Schicht heraussticht und welche Experten sich in benachbarten Schichten entsprechen. |
| **Weight shapes**, **MoE scanner**, **Tensor map** | Die Gewichte als Punktwolken, alle Experten auf einen Blick, und was sich bearbeiten lässt und was nicht. |
| **Model inspection**, **Model manual**, **Part cards** | Alles, was die GGUF-Datei über ein Modell aussagt, wie ein Token es durchquert und was jede Art von Teil tut. |
| **Trail map**, **Word set**, **Coordinates and words**, **Extra input (PLE)**, **Words and experts** | Was allein die Gewichte über Gedächtnis, Wörter und Experten verraten. Diese Tabs lesen die Datei, nicht das laufende Modell. |
| **Fix an answer** | Von einer falschen Antwort zu einer kleinen, getesteten und gespeicherten Änderung, oder zu dem Grund, warum es nicht möglich war. |
| **Compare and repair** | Zwei Dateien desselben Modells Tensor für Tensor vergleichen und aus der guten in das geladene Modell kopieren. |
| **Damage map** | Einen Tensor nach dem anderen beschädigen und jedes Mal wiederherstellen, um zu sehen, was kaputtgeht und ob dein Schnelltest es bemerken würde. |
| **Effect test**, **Edit strength**, **Two edits together**, **Tensors behind the effect**, **Restore by layer** | Eine Änderung messen: ob sie eine Wirkung hat, wie stark sie sein sollte, ob sie sich mit einer anderen verträgt und welche Tensoren und Schichten sie tragen. |
| **Timeline** | Jeder Schreibzugriff auf die Gewichte, der Reihe nach. |

Der Tab Agent sandbox macht das Ganze zu einer Testumgebung für **rekursive Selbstverbesserung**. Das Modell schlägt eine Änderung an sich selbst vor und sagt das Ergebnis voraus; die Änderung wird angewendet, gemessen und für den nächsten Versuch gespeichert. Ob sich etwas verbessert hat, entscheidet gewöhnlicher Code. Das Modell bewertet sich nie selbst.

## Aktueller Stand

- **Ein Modell, ein Rechner.** Wir arbeiten mit Qwen4-35B-A3B (Q8_0) und Gufo 0.42. Der Editor erreicht 412 der 882 Tensoren.
- **Bisher mit Qwen4 benutzt:** Weight editor, Pulse, beide Trace-Tabs, Outlier scan und Tensor names sowie der Debugger an einer gekürzten Kopie.
- **Mit Qwen4 noch nicht ausgeführt:** Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load und die Agent sandbox. Sie wurden mit einem früheren Modell gebaut und gemessen, Qwen3.8-Flash-Next (48 Schichten, 512 Experten pro Schicht).
- **Die 30 Tabs, die am 27. Dezember 2026 dazukamen:** Attention heads, Damage map und die Messungen hinter Layer translator liefen auf dem vollständigen Qwen4. Model inspection, Coordinates and words, Twin layers und Trail map liefen auf seiner Datei. Compare and repair hat ein 4B-Modell auf einem CPU-Server repariert, nicht auf der GPU. Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity und Make a circuit liefen bisher nur mit simulierten Modellen. Diese öffentliche Kopie hat ihre Tests mit simulierten Modellen bestanden; mit dem echten haben wir sie nicht ausgeführt.
- **Bisher hat keine Änderung eine Verbesserung gebracht, die den versiegelten Test überstanden hätte.** Was heute funktioniert: in ein laufendes Modell hineinsehen, es ändern und eine Idee sofort testen.
- **Ebenfalls vom früheren Modell:** die Messungen in [`examples/answer-swap`](../../examples/answer-swap) und in [`engine/gufo-residency`](../../engine/gufo-residency).

## Schnellstart

Du brauchst Linux, root, Python 3 und ein GGUF-Modell, das bereits auf **Gufo** läuft, der Engine, mit der das hier entwickelt wurde. Der einfache Editor funktioniert auch mit `llama-server`, aber dieser Weg ist deutlich weniger getestet. Bisher hat niemand diese Schritte mit einem frischen Klon durchgespielt. Rechne also damit, dass du etwas anpassen musst.

1. Installieren:
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. Den Server starten. Bearbeiten kannst du von einem Browser auf einem **anderen Rechner** aus, gib also dessen Netzwerk in `PESOS_REDES` frei. Trag nur Netzwerke ein, denen du vertraust: Es gibt kein Passwort. Um K-Quant-Tensoren wie Q4_K zu bearbeiten, setze `PESOS_GGML` auf die `libggml-base.so` von llama.cpp:
   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. Öffne auf diesem Rechner `http://MACHINE:8198/`, geh zum **Weight editor**, wähle einen Tensor, ändere einen Wert und stell eine Frage. **Restore this tensor** macht es rückgängig. Auf dem Rechner, auf dem das Modell läuft, zeigt das Panel alles an, lehnt Änderungen aber ab.

Die Tabs **Pulse** und **Trace** brauchen außerdem `gdb` und einen C-Compiler (`gcc` oder `clang`). Wenn einer von ihnen ein frisch geladenes Modell zum ersten Mal liest, hält er die Engine für etwa eine Sekunde an.

Die HTTP-API des Modells wird auf `127.0.0.1:8091` erwartet. Wenn deine woanders liegt, ändere `MODELO_API` in `live_weights_server.py` und `PORTA_MODELO` in `sandbox.py`.

<details>
<summary><b>Kommandozeile, ohne das Panel</b></summary>

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```
</details>

<details>
<summary><b>Das Modell sich selbst bearbeiten lassen oder einen Agenten anbinden</b></summary>

- **In der Sandbox:** Öffne den Tab **Agent sandbox**, kalibriere die Aufgaben, bereite das versiegelte Set vor, führe die Kontrollen aus und starte eine Unterhaltung. Auf dem Bildschirm heißt die Sandbox *cage* (Käfig). Sie benutzt `systemd-run`, `iptables` und eine Agenten-CLI, die mit dem lokalen Modell spricht.
- **Außerhalb der Sandbox:** Registriere `mcp_server.py` als stdio-MCP-Server. Dort kann ein Agent nur lesen und messen; Änderungen werden abgelehnt.
</details>

<details>
<summary><b>Konfiguration</b></summary>

| Variable | Standard | Bedeutung |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Netzwerke, die das Panel erreichen dürfen, durch Kommas getrennt |
| `PESOS_GGML` | (nicht gesetzt) | Pfad zur `libggml-base.so`; sie kann auch in `lib/` liegen |
| `PESOS_SKILL` | `skill/SKILL.md` | Skill-Datei, die in die Sandbox kopiert wird |
| `PESOS_AGENTE` | `claude` im PATH | Agentenprogramm, das in der Sandbox läuft |
| `PESOS_MODELS` | `~/models` | Ordner mit deinen GGUF-Dateien, durch `:` getrennt |
| `PESOS_ENGINE_SOURCES` | (nicht gesetzt) | Quellcode-Ordner der Engines, durch `:` getrennt. Part cards sucht dort die Zeile, die einen Tensor benutzt |
| `PESOS_FEELINGS` | `circuit_maker/states` | Ordner mit den aufgezeichneten Zuständen, aus denen Make a circuit seine Richtungen bildet. Sie liegen nicht im Repository |
| `PESOS_CAPTURE_ENGINE`, `PESOS_CAPTURE_MODEL` und weitere | (nicht gesetzt) | Die Capture-Engine: siehe [ihre README](../../engine/gufo-capture/README.md#tell-the-panel-where-it-is) |

Beim ersten Start legt der Server einen Eigentümerschlüssel in `/etc/pesos-vivo/pesos-dono.chave` an, den nur root lesen kann. Routen, die eine Änderung eingeschaltet lassen, verlangen ihn. [`deploy/live-weights.service`](../../deploy/live-weights.service) ist ein Beispiel für eine systemd-Unit.
</details>

## So funktioniert es

<p align="center"><img src="../../docs/how-it-works.svg" alt="Diagramm: das laufende Modell, der live-weights-Server, das Panel, die GGUF-Datei, die Sandbox und der Prüfer" width="100%"></p>

1. Der Server findet den Prozess des Modells und ordnet die Tensoren der GGUF-Datei ihren Adressen im GPU-Speicher zu.
2. Er liest und schreibt diese Adressen über `/proc/<pid>/mem`, während das Modell weiter antwortet.
3. Zum Rückgängigmachen kopiert er die ursprünglichen Bytes aus der Datei zurück.

Was jede Datei tut: [`docs/files.md`](docs/files.md).

## Grenzen

- **Nicht jeder Tensor lässt sich bearbeiten.** Bei Qwen4-35B-A3B erreicht der Editor 412 von 882.
- **Die Engine ist entscheidend.** Sie muss die Gewichte in GPU-Speicher halten, der in ihren eigenen Prozess eingeblendet ist. Wenn `llama-server` die Datei über mmap liest, klick zuerst auf **Make editable**.
- **Die Architektur ist entscheidend.** Die Tools für Experten, Router und Schichten setzen das Entwicklungsmodell voraus: ein Mixture-of-Experts-Modell, das auf Gufo läuft.
- **Ein Effekt gilt für die Fragen, die du gemessen hast.** Er benennt nicht „den Experten, der für eine Fähigkeit zuständig ist“, und sagt auch nichts über die Qualität eines anderen GGUF-Formats voraus.
- **Partial load braucht eine gepatchte Engine,** um Schichten zwischen VRAM und RAM zu verschieben und die Expertennutzung aufzuzeichnen. Der Patch in [`engine/gufo-residency`](../../engine/gufo-residency) ist für Gufo 0.37.0 und Qwen3.8-Flash-Next. Für Qwen4 gibt es noch keinen.
- **Auch der Debugger braucht eine gepatchte Engine:** mit dem Patch in [`engine/gufo-debugger`](../../engine/gufo-debugger), für Gufo 0.42.0 und Qwen4-35B-A3B, ohne MTP.
- **Pulse liest nur Qwen4 auf Gufo** und holt sich die Adressen aus den Symbolen der Engine. Mit einem Build ohne Symbole oder einer anderen Engine funktioniert es nicht.
- **Die Trace-Tabs lesen dieselbe Engine wie Pulse:** Gufo 0.42.0 mit Qwen4-35B-A3B; alles andere wird abgelehnt. Die Engine ist nicht gepatcht, deshalb wird jeder Schritt wiederholt, bis alle Schichten erfasst sind. Das ist langsamer als eine normale Antwort (16 Textstücke brauchten in unserem Lauf etwa 5 s). Ein Wort, das das Modell für sehr unwahrscheinlich hält, bleibt eventuell ungelesen, und die Seite sagt das auch.
- **Ein Teil des Trace-Codes lief in dieser Kopie nur mit einem simulierten Modell:** „Compare with the original“, der Experten-Breakpoint und der Button „See what decided“ bestehen ihre Tests, wurden aber nicht mit dem echten Modell ausgeführt. Einen Weg zu lesen und ihn über die Tensoren zu zeichnen dagegen schon.
- **Portugiesisch im Code.** Panel, Kommentare und Meldungen sind auf Englisch; Bezeichner und die Fragen, die an das Modell gehen, sind auf Portugiesisch.
- **Vier Tabs brauchen die Capture-Engine:** Attention heads, Layer translator, Creativity und Make a circuit. Sie ist eine zweite Kopie von Qwen4 auf Gufo 0.42.0, gebaut mit [`engine/gufo-capture`](../../engine/gufo-capture), und belegt etwa 38 GB GPU-Speicher. Der Schub in Creativity braucht außerdem eine eigene Richtung von dir in `creativity/push.npy`.
- **Restore by layer braucht die Engine des Debuggers** und startet mit keiner anderen.
- **Die neueren Tabs sind im Code auf Portugiesisch geschrieben** und werden über ein Wörterbuch am Anfang von `bindings.js` auf Englisch angezeigt. Ein Satz, der dort fehlt, erscheint auf Portugiesisch.

## Technische Befunde

Kurze Texte über Dinge, die wir beim Bau dieses Tools gemessen haben. Jeder sagt, was gemessen wurde, was nicht und wo es scheitert. Es sind Notizen zu einem Modell auf einem Rechner, keine Fachartikel mit Peer-Review.

- [Ein Überlauf von 4 KB beim Schreiben in den GPU-Speicher über /proc/PID/mem](../../findings/03-vram-write-spill.md): Unter amdgpu kann ein Schreibzugriff, der nicht an einer Grenze von 4 KB beginnt, einen anderen Tensor verändern. Jede Anfrage an der Grenze zu teilen hat das in unseren Tests behoben.
- [Prüfung einer Gewichtsänderung, die das Modell selbst gewählt hat](../../findings/04-self-edit-controls.md): Die Änderung schlägt 10 echte, themenfremde Richtungen und scheitert bei der Hälfte der Formulierungen. Eine zufällige Richtung erwies sich als schwache Kontrolle.
- [Zeilen einer Matrix mischen: Die Antworten bewegen sich in beide Richtungen, bevor das Modell schlechter wird](../../findings/05-sideways-step.md): Mit bis zu 512 von 2,048 gemischten Zeilen bewegten sich etwa 9 von 10 Textstellen, und das Modell wurde insgesamt nicht schlechter. Ab 1,024 Zeilen wurde es schlechter, vor allem bei Erzählung und Gefühlen.
- [Eine Ja/Nein-Antwort in verschiedenen Tiefen lesen und schreiben](../../findings/08-depth-read-write.md): Eine einzige hinzugefügte Richtung macht aus „No“ ein „Yes“, bei 11 von 11 ungesehenen Paaren in drei Tiefen, jede mit eigenem Stärkebereich; eine zufällige Richtung gleicher Größe kippt keine Antwort. Nicht getestet: ob sie die Tatsache trägt oder nur „Yes“ begünstigt.
- [Ausgewählte Neuronen drehen oder eine Richtung bearbeiten: ein Vergleich](../../findings/02-neuron-rotation.md): Mit den ausgewählten Neuronen nannte das Modell bei 24 von 30 Themen den erwarteten Fakt, mit zufälligen bei 4, 0 und 1. Gegenüber der Richtung ist das Ergebnis nicht eindeutig.
- [Wie gut der Indexer der Sparse Attention die Dense Attention ordnet](../../findings/01-indexer-lens.md): Die Blöcke, die er auswählt, enthalten 0.583 der Attention-Masse in seiner eigenen Schicht und 0.506 vier Schichten weiter.
- [Emotionsrichtungen während der eigenen Antwort des Modells](../../findings/12-own-reply-route.md): Zufriedenheit steigt, wenn es ein Ergebnis abliefert, ob richtig oder falsch. Die Schicht, in der ein Anstoß eintritt, bestimmt, wie stabil der Satz ist: gleich in 0 von 36 Wiederholungen in Schicht 6 und in 29 von 36 in Schicht 22.
- [Emotionen vor der Antwort lesen](../../findings/11-reading-emotions.md): Was die schreibende Person fühlt, wird bei 52% von 100 neuen Berichten richtig benannt, unter 22 Namen. Nachrichten einer gefährdeten Person heben sich im Modell deutlich ab, doch nur 8 von 12 Antworten verweisen auf Hilfe.
- [Welche Wörter zu einem Thema gehören](../../findings/10-theme-threshold.md): Die Ähnlichkeit zum Zentrum des Themas liegt in 96% der Fälle richtig, mit einer Schwelle für alle Themen. Wer dem jeweils nächsten Wort folgt, verlässt die meisten Themen.
- [Ein Neugier-Schub und eine Sättigungs-Bremse](../../findings/07-curiosity-satiety.md): ein negatives Ergebnis bei 40 Umfüllrätseln mit Wasserkrügen. Der vollständige Schaltkreis lieferte 35 richtige Antworten, dieselbe Schleife ohne Schub 37 und mit zufälligem Schub 39. Die Rätsel waren zu leicht, um lange Suchen zu prüfen.

## Verwandte Projekte

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): die Gewichte eines Modells als Formen sehen.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): die Bearbeitungsmethoden als kleine numpy-Bibliothek.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): in jeden Experten eines GGUF-Modells hineinsehen, ohne es zu laden.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): alles lesen, was eine GGUF-Datei über ein Modell aussagt, und zwei Dateien vergleichen.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): der Debugger als eigenes Projekt, mit einer simulierten Engine zum Ausprobieren ohne GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): der Tab Partial load als eigenes Projekt, mit einer simulierten Engine zum Ausprobieren ohne GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): die eigenen Tests prüfen, indem man das Modell absichtlich beschädigt.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): was sich zwischen zwei GGUF-Dateien geändert hat, Tensor für Tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): lernen, wie ein Modell innen funktioniert, mit interaktiven 3D-Seiten.

## Community

Fragen, Ergebnisse und Ideen sind im [Live-weights-Discord](https://discord.gg/Xqzf6Md7jb) willkommen.

## Dieses Projekt unterstützen

Hilf mir, mein Labor, meine Experimente und diese Tools zu verbessern. Jede Spende fließt in Hardware, RAM und die Stromrechnung.

[![Mit PayPal spenden](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), nur über das Bitcoin-Netzwerk:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Sende mehr als 0.000005 BTC: Kleinere Beträge werden möglicherweise nicht gutgeschrieben.

**USDT, nur über BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Sende mehr als 0.01 USDT: Kleinere Beträge werden möglicherweise nicht gutgeschrieben.

**USDT, nur über Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Sende mehr als 0.01 USDT: Kleinere Beträge werden möglicherweise nicht gutgeschrieben.

## Lizenz

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Aero-by-AI. Die Patches für Gufo stehen unter MIT: siehe [NOTICE](../../NOTICE).

## Warum es das gibt

Möge das Zeitalter der Entdeckungen beginnen, interaktiv und in Echtzeit. Die Gewichte laufen auf deinem Rechner: Du kannst sie öffnen, lesen und ändern. Verteidige immer das Recht, deine Hardware und deine Software zu studieren, zu bauen, zu bearbeiten, zu verändern und zu besitzen. Das hier ist mit Wissen entstanden, das der Menschheit gehört. Lass nicht zu, dass daraus ein geschlossenes Produkt in den Händen weniger wird.
