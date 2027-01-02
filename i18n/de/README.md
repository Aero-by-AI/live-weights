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

Mit **live-weights** änderst du die Gewichte eines lokalen LLM, während es läuft. Frage stellen, Zahl ändern, noch einmal fragen, rückgängig machen. Kein Neuladen, kein Training, und die Modelldatei auf der Festplatte ändert sich nur, wenn du eine Änderung in sie exportierst. Derzeit läuft es mit Qwen4-35B-A3B, einem Mixture-of-Experts-Modell mit 35B, auf einem AMD-Rechner. Der Gewichtseditor funktioniert mit zwei Engines: **Gufo** und **llama.cpp** (`llama-server`).

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="Das Panel mit geöffnetem Weight editor und Qwen4" width="100%"></p>
<p align="center"><sub>Das Panel mit Qwen4. Links: alle Tools, nach Arbeitsphasen gruppiert. Mitte: die Tensoren und die Zahlen eines davon, bereit zum Bearbeiten. Rechts: das Modell fragen und vorher und nachher vergleichen.</sub></p>

<p align="center"><img src="../../docs/architecture.svg" alt="Architektur: Der Browser, eine KI über MCP und der Agent in der Sandbox erreichen den Server, der das laufende Modell befragt und Gewichte in dessen Speicher schreibt; jede Wiederherstellung kommt aus der GGUF-Datei" width="100%"></p>

[Was du tun kannst](#was-du-tun-kannst) · [Debugger](#debugger) · [Pulse](#pulse) · [Einem Wort folgen](#einem-wort-durch-das-modell-folgen) · [Das Modell hat sich selbst bearbeitet](#das-modell-hat-sich-selbst-bearbeitet) · [Schnellstart](#schnellstart) · [Aktueller Stand](#aktueller-stand) · [Befunde](#technische-befunde)

> [!WARNING]
> Der Server läuft als **root** und schreibt in den Speicher eines anderen Prozesses. Ein falscher Schreibzugriff kann das geladene Modell unbrauchbar machen, bis du es wiederherstellst oder neu lädst. Gib den Port nur in einem Netzwerk frei, dem du vertraust.

<a id="about-the-method"></a>

## Zur Methode: exploratives Experimentieren

Die Studien und Tests in diesem Repository entstehen durch *exploratives Experimentieren*: Sie gehen von einem ersten Konzept aus, nicht von fertiger Theorie, und folgen dem, was die Experimente zeigen. Man kann keinen völlig neuen Ort erreichen, wenn man ein Handbuch hat, das schon sagt, wie der Weg aussieht und wie er funktioniert.

Deshalb findest du mitten in wissenschaftlichen Teilen fantasievolle Namen und Analogien, manchmal für Dinge, die bereits einen Fachbegriff haben. Hier zum Beispiel: Ein *skeleton* (Skelett) ist eine GGUF-Datei mit leeren Bereichen (sparse), der *cage* (Käfig) ist eine Sandbox, und *layer twins* (Schicht-Zwillinge) sind Experten verschiedener Schichten, die zueinander passen. Der Name zeigt, wie die Idee erkundet wurde. Was jedes Ergebnis trägt, sind die Messungen, Kontrollen und Grenzen, die daneben stehen.

## Warum

Wer eine Idee an den Gewichten eines Modells ausprobieren will, muss normalerweise den Checkpoint bearbeiten, ihn konvertieren, quantisieren und neu laden. Hier bleibt das Modell geladen, und du änderst die Zahlen dort, wo sie schon sind.

- **Schnell:** Du fragst direkt nach der Änderung noch einmal, ohne neu zu laden.
- **Umkehrbar:** Jeder einzelne Tensor oder alle zusammen lassen sich aus der Datei auf der Festplatte wiederherstellen. **Check restore** vergleicht die Gewichte mit dieser Datei.
- **Ehrlich bei der Quantisierung:** Jeder Schreibzugriff wird im Format des jeweiligen Tensors gespeichert (Q4_K, Q5_1, Q8_0...), und der Editor zeigt, wie weit der gespeicherte Wert von dem abweicht, den du wolltest.
- **Bereit zum Behalten:** **Export to the GGUF** schreibt nur die bearbeiteten Tensoren in eine Kopie des Modells oder in die Datei selbst. Keine Konvertierung und keine neue Quantisierung.

## Was du tun kannst

Das Panel hat 48 Tools, angeordnet in der Reihenfolge der Arbeit. Die Frage, die du oben eingibst, gilt für alle gemeinsam. Die Seite [Die Tabs](docs/tabs.md) erklärt jedes einzelne.

| Phase | Wofür sie da ist | Tools |
|---|---|---|
| **Fragen (Ask)** | Einer Antwort durch die Schichten folgen: die Wahrscheinlichkeit jedes Wortes, die benutzten Experten, worauf jeder Attention-Kopf schaut, welche Schichten den Ausschlag gaben | Activation trace, Answer grid, Expert board, Word circuit, Attention heads, Layer translator, Creativity, Make a circuit, Trace comparison |
| **Bereich (Region)** | Finden, wo im Modell ein Thema oder ein Messwert heraussticht | Subjects, State map, Layer tracks, Twin layers |
| **Teil (Part)** | Die Zahlen eines Tensors lesen und bearbeiten, die Gewichte als Formen sehen, alle Experten scannen, lesen, was die Datei aussagt | Weight editor, Outlier scan, Weight shapes, MoE scanner, Trail map, Tensor names, Part cards, Model manual, Model inspection, 3D architecture, Fine-tune changes, Tensor map, Word set, Extra input (PLE), Coordinates and words, Words and experts |
| **Bearbeiten (Edit)** | Von einer falschen Antwort zu einer kleinen, getesteten Änderung kommen, eine Antwort austauschen, steuern, prunen, Tensoren aus einer guten Datei kopieren | Fix an answer, Compare and repair, Targeted answer edit, Steering directions, Expert pruning, Edit presets, Pulse |
| **Prüfen (Approve)** | Eine Änderung messen: ob sie eine Wirkung hat, wie stark sie sein sollte, was sie trägt, ob sie zurückgehaltene Fragen besteht | Validation, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer |
| **Behalten (Keep)** | Ausgewählte Änderungen erneut anwenden, wenn das Modell neu geladen wird, und jeden Schreibzugriff der Reihe nach sehen | Persistent edits, Timeline |
| **Labor (Lab)** | Das Modell mitten in einem Wort anhalten, nur einen Teil davon laden, es absichtlich beschädigen, es an seinen eigenen Gewichten arbeiten lassen | Partial load, Agent sandbox, Debugger, Damage map |

Was du scannst, wird gespeichert und erscheint in den Darstellungen: Die Ergebnisse von Trail map, Twin layers und MoE scanner werden zu Spuren in **Layer tracks** und zu Farben in **Weight shapes**.

<p align="center"><img src="../../docs/layer-tracks-qwen4.png" alt="Layer tracks mit Qwen4: eine Spur pro Messwert, über die 40 Schichten" width="100%"></p>
<p align="center"><sub>Layer tracks: die gespeicherten Messwerte von Qwen4, jeder als eigene Spur, über seine 40 Schichten.</sub></p>

Die Agent sandbox macht das Ganze zu einer Testumgebung für **rekursive Selbstverbesserung**. Das Modell schlägt eine Änderung an sich selbst vor und sagt das Ergebnis voraus; die Änderung wird angewendet, gemessen und für den nächsten Versuch gespeichert. Ob sich etwas verbessert hat, entscheidet gewöhnlicher Code. Das Modell bewertet sich nie selbst.

## Debugger

Breakpoints für ein Sprachmodell. Der Debugger hängt sich von außen an eine bereits laufende Engine, so wie gdb, und arbeitet an der Antwort, während sie berechnet wird:

- **Anhalten** nach jeder beliebigen Schicht, mitten in einem Wort, bei noch nicht beendetem Durchlauf.
- **Lesen und ändern:** den Zustand an dieser Schicht multiplizieren, einzelne Werte ändern, ihn an einen anderen Haltepunkt kopieren, rückgängig machen.
- **Eine Schicht weitergehen** oder an derselben Stelle **fortsetzen**. Der angehaltene Durchlauf geht weiter; er wird nicht neu gestartet.
- **Vergleichen** mit derselben Frage, die ohne Anhalten läuft. Wenn du nichts änderst, müssen beide Antworten gleich sein.

Soweit wir wissen, ist er der erste, der von außen einen Forward-Pass anhält, dich den Zustand ändern lässt, eine Schicht weitergeht und fortsetzt: Wir haben uns 16 Debugger und ähnliche Tools angesehen und keines gefunden, das alle vier Dinge kann.

Gufo muss mit dem Patch in [`engine/gufo-debugger`](../../engine/gufo-debugger) gebaut sein. Mit einem auf 4 Schichten gekürzten Qwen4-35B-A3B ergab Anhalten und Fortsetzen eine bitidentische Antwort. Das vollständige Modell, bei Schicht 20 angehalten, tat dasselbe in 300 von 300 Texten. Die übrigen Tests liefen nur auf dem gekürzten Modell. Alle Ergebnisse stehen in der [README des Patches](../../engine/gufo-debugger/README.md#what-we-tested).

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Der Tab Pulse mit Qwen4: Zwei Antworten durchqueren die 40 Schichten, danach werden die Schichten durchsucht und eine nach der anderen bearbeitet" width="100%"></p>
<p align="center"><sub>Wiedergabe eines aufgezeichneten Laufs mit Qwen4, beschleunigt und gekürzt. Jede Linie ist ein Wort auf seinem Weg durch die 40 Schichten. Dieser Lauf endete ohne angenommene Änderung: Kein Teil hat die Frage zuverlässig richtig beantwortet.</sub></p>

Du schreibst eine Frage und die richtige Antwort. Pulse findet die Stelle, an der das Modell von dieser Antwort abweicht, und sucht die kleinste Änderung, die es zurückbringt:

- **Walk:** Das Modell geht Wort für Wort durch die richtige Antwort und dann durch seine eigene. Dieser Teil liest nur.
- **Pulse:** Der Tab durchsucht die Schichten, beginnt dort, wo ein Eingriff am meisten bringt, und behält in jeder nur, was besser ist als eine Zufallskontrolle.
- **Entscheiden:** Er sucht den kleinsten Teil, dessen geschriebene Antwort stimmt, auch mit 10% mehr und weniger Stärke, und vergleicht ihn mit 10 zufälligen Störungen.
- **Zurückgeben:** Die Gewichte gehen auf das Original zurück, und das Ergebnis wird als Fall gespeichert, den du wieder öffnen kannst.

Pulse braucht Gufo mit Qwen4-35B-A3B, `gdb` und einen C-Compiler. Die Engine braucht keinen Patch. Siehe [was wir getestet haben](../../engine/layer-spy/README.md#what-we-tested).

## Einem Wort durch das Modell folgen

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Ein Wort einer laufenden Antwort auf seinem Weg durch die 40 Schichten von Qwen4" width="100%"></p>

Ein Wort einer laufenden Antwort, im Tab **Trace comparison**. Jede Wolke ist derselbe Tensor in einer Schicht, die gelben Punkte sind die Zeilen, die das Wort am stärksten aktiviert, und die Linie ist sein Weg von Schicht zu Schicht.

## Das Modell hat sich selbst bearbeitet

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 hat im laufenden Betrieb vier seiner eigenen Schichten bearbeitet: vorher nennt es keine Opferzahl für die Große Chinesische Hungersnot, nachher schon" width="100%"></p>

Wir haben Qwen4 [16 schriftliche Regeln](docs/minimal-edit-rules.md) und die Tools dieses Panels gegeben und es an seinen eigenen Gewichten arbeiten lassen. Es hat die Frage ausgesucht, seine 40 Schichten durchsucht und sich für eine Änderung an den Schichten 20 bis 23 entschieden. Ein Skript hat die einzelnen Schritte nur ausgeführt und protokolliert.

- **Vorher und nachher:** Auf die Frage, wie viele Menschen in der Großen Chinesischen Hungersnot starben, nennt das Original bei ausgeschaltetem Denkmodus keine Zahl. Das geänderte Modell antwortet, dass offizielle chinesische Quellen „15 bis 20 Millionen zusätzliche Todesfälle“ angeben.
- **Gegen Kontrollen:** Bei 12 Formulierungen der Frage ergab seine Änderung in 6 eine Opferzahl, Richtungen aus themenfremden Fragen in 2 von 120 Antworten, zufällige in 3 von 60 und das Originalmodell in keiner.
- **Sie ergänzt kein fehlendes Wissen:** Mit eingeschaltetem Denkmodus nennt schon das Original die Opferzahl in allen 12 Formulierungen.
- **Keine sichtbaren Einbußen in Mathematik:** Mit eingeschaltetem Denkmodus lösen das Original und das geänderte Modell jeweils 130 der 134 schwierigsten Aufgaben aus MATH-500. Ein Verlust von weniger als etwa 6 Aufgaben würde nicht auffallen.
- **Sie hat einige Antworten verschlechtert:** Von 12 anderen Fragen zu zensierten Themen verrieten zwei mehr, zwei wurden ausführlicher, aber mit neuen Fehlern, und zwei wurden schlechter. Auch die genannte Zahl ändert sich mit der Stärke der Änderung.

Das ist ein einzelner Fall, kein Benchmark. Das Skript, die vollständigen Logs, die Folgetests und der frühere Lauf, der an der Zufallskontrolle gescheitert ist, liegen in [`examples/self-edit`](../../examples/self-edit).

## Schnellstart

Du brauchst Linux, root, Python 3 und ein GGUF-Modell, das bereits auf **Gufo** oder **llama.cpp** (`llama-server`) läuft. Das Panel findet die laufende Engine selbst. Der größte Teil der Arbeit fand bisher auf Gufo statt; unter [Grenzen](#grenzen) steht, welche Tools es brauchen. Bisher hat niemand diese Schritte mit einem frischen Klon durchgespielt. Rechne also damit, dass du etwas anpassen musst.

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

Bei `llama-server` liest das Panel den Port aus der Kommandozeile der Engine (8080, wenn keiner angegeben ist). Bei Gufo wird die API des Modells auf `127.0.0.1:8091` erwartet; wenn deine woanders liegt, ändere `MODELO_API` in `live_weights_server.py` und `PORTA_MODELO` in `sandbox.py`.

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
| `LIVE_WEIGHTS_URL` | (keine) | Adresse der Engine, wenn das Panel sie nicht über ihren eigenen Port erreicht (ein Container, ein anderer Rechner). Läuft der Prozess der Engine nicht auf diesem Rechner, kannst du Fragen stellen, aber nichts bearbeiten |
| `LIVE_WEIGHTS_START` | (keine) | Befehl, der das Modell startet, etwa `systemctl start my-model`. **Prepare for editing** führt ihn aus, wenn das Modell nicht läuft. Ohne ihn startest du das Modell selbst |
| `LIVE_WEIGHTS_MODEL` | (keine) | Modellname, der an die Engine geschickt wird, statt des von ihr gemeldeten |
| `LIVE_WEIGHTS_API_KEY` | (keine) | API-Schlüssel der Engine, falls sie einen verlangt |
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

## Aktueller Stand

- **Ein Modell, ein Rechner.** Wir arbeiten mit Qwen4-35B-A3B (Q8_0) und Gufo 0.42. Der Editor erreicht 648 der 882 Tensoren.
- **Bisher hat keine Änderung eine Verbesserung gebracht, die den versiegelten Test überstanden hätte.** Was heute funktioniert: in ein laufendes Modell hineinsehen, es ändern und eine Idee sofort testen.
- **Diese öffentliche Kopie** hat ihre Tests mit simulierten Modellen bestanden. Die Läufe unten stammen von unserer eigenen Kopie. Fehlt ein Tool in der Tabelle, wurde für diese Liste kein echter Lauf bestätigt.

| Ausgeführt mit | Tools |
|---|---|
| **Dem vollständigen Qwen4** | Weight editor, Pulse, Activation trace, Trace comparison, Outlier scan, Tensor names, Attention heads, Damage map, die Messungen hinter Layer translator |
| **Der Datei von Qwen4, ohne das laufende Modell** | Model inspection, 3D architecture, Coordinates and words, Twin layers, Trail map, MoE scanner, Weight shapes, Layer tracks |
| **Einem auf 4 Schichten gekürzten Qwen4** | Debugger. Am vollständigen Modell wurde nur ein einziger Halt getestet, an Schicht 20 |
| **llama.cpp (`llama-server`)** | Weight editor, mit Qwen3-4B auf der GPU (Vulkan) und einem winzigen Testmodell auf der CPU. Compare and repair, mit Qwen3-4B auf der CPU |
| **Einem anderen Modell** | Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load und Agent sandbox, mit dem früheren Qwen3.8-Flash-Next |
| **Nur simulierten Modellen** | Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity, Make a circuit; in Activation trace „Compare with the original“, der Experten-Breakpoint und „See what decided“ |

## Grenzen

- **Nicht jeder Tensor lässt sich bearbeiten.** Die Engine muss die Gewichte in GPU-Speicher halten, der in ihren eigenen Prozess eingeblendet ist. Wenn `llama-server` die Datei über mmap liest, klick zuerst auf **Make editable**.
- **Einige Tools funktionieren nur mit Gufo:** Pulse, die Trace-Tabs, Answer grid, Expert board, Word circuit, Subjects, die Tools, die eine gepatchte Engine brauchen (siehe unten), und im Weight editor die Experten der letzten Frage und die Konzepte. Pulse und die Trace-Tabs lesen nur Qwen4-35B-A3B auf Gufo 0.42.0, und zwar aus einem Build, der seine Symbole behält. Die übrigen Tools, die das laufende Modell benutzen, sind bei `llama-server` nicht gesperrt, aber dort liefen bisher nur Weight editor und Compare and repair, und Persistent edits und Agent sandbox suchen das Modell auf Port 8091. Viele setzen außerdem ein Mixture-of-Experts-Modell voraus.
- **Ein Effekt gilt für die Fragen, die du gemessen hast.** Er benennt nicht „den Experten, der für eine Fähigkeit zuständig ist“, und sagt auch nichts über die Qualität eines anderen GGUF-Formats voraus.
- **Einige Tools brauchen eine gepatchte Engine:**

  | Patch | Tools | Für |
  |---|---|---|
  | [`engine/gufo-debugger`](../../engine/gufo-debugger) | Debugger, Restore by layer | Gufo 0.42.0 und Qwen4-35B-A3B, ohne MTP |
  | [`engine/gufo-capture`](../../engine/gufo-capture) | Attention heads, Layer translator, Creativity, Make a circuit | Gufo 0.42.0. Lädt eine zweite Kopie von Qwen4: etwa 38 GB GPU-Speicher |
  | [`engine/gufo-residency`](../../engine/gufo-residency) | Partial load, um Schichten zu verschieben und die Expertennutzung aufzuzeichnen | Gufo 0.37.0 und Qwen3.8-Flash-Next. Für Qwen4 gibt es noch keinen |

- **Einige Dateien sind nicht enthalten:** die Profile für Expert pruning ([`experiments/pruning_search.py`](../../experiments/pruning_search.py) erstellt sie), die Schubrichtung für Creativity (`creativity/push.npy`) und ein Edit preset, das zu Qwen4 passt.
- **Portugiesisch im Code.** Bezeichner und die Fragen, die an das Modell gehen, sind auf Portugiesisch. Die neueren Tabs werden auf dem Bildschirm über ein Wörterbuch übersetzt, und ein Satz, der dort fehlt, erscheint auf Portugiesisch.

## Technische Befunde

Notizen über Dinge, die wir beim Bau dieses Tools gemessen haben, zu einem Modell auf einem Rechner, ohne Peer-Review. Jede sagt, was nicht gemessen wurde und wo es scheitert; die Zusammenfassung steht in [`findings`](../../findings/README.md).

- [Ein Überlauf von 4 KB beim Schreiben in den GPU-Speicher über /proc/PID/mem](../../findings/03-vram-write-spill.md): Unter amdgpu kann ein nicht ausgerichteter Schreibzugriff einen anderen Tensor verändern.
- [Prüfung einer Gewichtsänderung, die das Modell selbst gewählt hat](../../findings/04-self-edit-controls.md): Eine zufällige Richtung erwies sich als schwache Kontrolle.
- [Zeilen einer Matrix mischen](../../findings/05-sideways-step.md): Die Antworten bewegen sich in beide Richtungen, bevor das Modell schlechter wird.
- [Eine Ja/Nein-Antwort in verschiedenen Tiefen lesen und schreiben](../../findings/08-depth-read-write.md): Eine einzige hinzugefügte Richtung macht aus „No“ ein „Yes“, bei 11 von 11 ungesehenen Paaren.
- [Ausgewählte Neuronen drehen oder eine Richtung bearbeiten: ein Vergleich](../../findings/02-neuron-rotation.md): Die Auswahl der Neuronen macht einen Unterschied; gegenüber der Richtung ist das Ergebnis nicht eindeutig.
- [Wie gut der Indexer der Sparse Attention die Dense Attention ordnet](../../findings/01-indexer-lens.md): Die Blöcke, die er auswählt, enthalten 0.583 der Attention-Masse in seiner eigenen Schicht.
- [Emotionsrichtungen während der eigenen Antwort des Modells](../../findings/12-own-reply-route.md): Die Schicht, in der ein Schub eintritt, bestimmt, wie stabil der Satz ist.
- [Emotionen vor der Antwort lesen](../../findings/11-reading-emotions.md): Was die schreibende Person fühlt, wird bei 52% von 100 neuen Berichten richtig benannt, unter 22 Namen.
- [Welche Wörter zu einem Thema gehören](../../findings/10-theme-threshold.md): Eine einzige Schwelle für alle Themen liegt in 96% der Fälle richtig.
- [Ein Neugier-Schub und eine Sättigungs-Bremse](../../findings/07-curiosity-satiety.md): ein negatives Ergebnis bei 40 Umfüllrätseln mit Wasserkrügen.

## Verwandte Projekte

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): die Gewichte eines Modells als Formen sehen.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): die Bearbeitungsmethoden als kleine numpy-Bibliothek.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): in jeden Experten eines GGUF-Modells hineinsehen, ohne es zu laden.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): alles lesen, was eine GGUF-Datei über ein Modell aussagt, und zwei Dateien vergleichen.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): der Debugger als eigenes Projekt, mit einer simulierten Engine zum Ausprobieren ohne GPU.
- [partial-load](https://github.com/Aero-by-AI/partial-load): der Tab Partial load als eigenes Projekt, mit einer simulierten Engine zum Ausprobieren ohne GPU.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): die eigenen Tests prüfen, indem man das Modell absichtlich beschädigt.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): was sich zwischen zwei GGUF-Dateien geändert hat, Tensor für Tensor.
- [finetune-diff](https://github.com/Aero-by-AI/finetune-diff): was ein Finetuning geändert hat, ohne es herunterzuladen. Das ist auch der Tab Fine-tune changes.
- [weights-mcp](https://github.com/Aero-by-AI/weights-mcp): lässt die KI, die du bereits nutzt, GGUF-Dateien lesen, vergleichen und prüfen und das in diesem Panel laufende Modell lesen. Sie kann dieses Modell auch bearbeiten, wenn du das einschaltest.
- [demiurge](https://github.com/Aero-by-AI/demiurge): eine Engine, die Qwen4 von der Festplatte ausführt, zeigt, welche Teile ein Wort gewählt haben, und sie zur Prüfung herausnimmt.
- [pulse-core](https://github.com/Aero-by-AI/pulse-core): eine kleine Sprache für Schaltkreise, die in ein Modell eingesetzt und wieder herausgenommen werden. Sie laufen in Demiurge.
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): Qwen4-35B-A3B zerlegt: jeder Tensor, seine Gleichungen und wie jede Aussage geprüft wurde.
- [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi): die Suche nach rekursiver Selbstverbesserung hinter diesen Tools, mit den Zahlen und den Fehlern.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): lernen, wie ein Modell innen funktioniert, mit interaktiven 3D-Seiten.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): welche Experten einer Schicht zu den Experten einer anderen passen, allein aus der Modelldatei.
- [trail-map](https://github.com/Aero-by-AI/trail-map): wie lange sich jeder SSM-Kopf eines Modells tendenziell erinnert, allein aus der Modelldatei.
- [part-cards](https://github.com/Aero-by-AI/part-cards): was jeder Tensortyp liest, schreibt und berechnet, mit der Codezeile der Engine, die es zeigt.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): die Gewichte eines Sprachmodells lesen und bearbeiten, während es läuft.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): lässt das Modell in einer geschlossenen Box an seinen eigenen Gewichten arbeiten und macht am Ende alles rückgängig.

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

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). Die Patches für Gufo stehen unter MIT: siehe [NOTICE](../../NOTICE).

## Warum es das gibt

Möge das Zeitalter der Entdeckungen beginnen, interaktiv und in Echtzeit. Die Gewichte laufen auf deinem Rechner: Du kannst sie öffnen, lesen und ändern. Verteidige immer das Recht, deine Hardware und deine Software zu studieren, zu bauen, zu bearbeiten, zu verändern und zu besitzen. Das hier ist mit Wissen entstanden, das der Menschheit gehört. Lass nicht zu, dass daraus ein geschlossenes Produkt in den Händen weniger wird.
