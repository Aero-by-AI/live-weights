[English](../../../docs/partial-load.md) · [中文](../../zh/docs/partial-load.md) · [हिन्दी](../../hi/docs/partial-load.md) · [Español](../../es/docs/partial-load.md) · [العربية](../../ar/docs/partial-load.md) · [Hrvatski](../../hr/docs/partial-load.md) · [Български](../../bg/docs/partial-load.md) · [Italiano](../../it/docs/partial-load.md) · **Deutsch**

# Partial load

So benutzt du den Tab **Partial load** (teilweises Laden). Zurück zur [README](../README.md).

Der Tab hat drei Blöcke. Die ersten beiden brauchen für ihre Hauptfunktionen eine gepatchte Engine; der dritte, **Skeleton** (Skelett), nicht. Ein Skelett ist ein Sparse-GGUF.

> [!NOTE]
> Den Patch gibt es nur für Gufo 0.37.0 mit Qwen3.8-Flash-Next, dem Modell, mit dem dieser Tab entstanden ist. Mit Qwen4 haben wir den Tab noch nicht benutzt.

Was auf einer echten Engine gelaufen ist, auf einem Rechner: der Block für VRAM und RAM (acht ausgelagerte Schichten machten 12.8 GiB VRAM frei, mit demselben Text bei jeder Messung), das Aufzeichnen und Analysieren der Expertennutzung (auch bei zwei gleichzeitigen Unterhaltungen) und das Erstellen eines Skeletts. Dieses war identisch mit dem aus einem früheren eigenständigen Lauf, in dem das Hineinholen aller Schichten die Antworten des vollständigen Modells ergab. Hineinholen und Leeren über den Tab liefen bisher nur in den Tests, mit einer simulierten Engine.

**VRAM und RAM.** Stell **Layers in VRAM** ein und klick auf **Apply**: Die letzten Schichten wandern in den RAM oder zurück, während das Modell geladen bleibt. **Measure** erzeugt 200 Token mit einer festen Frage und fügt einer Tabelle eine Zeile hinzu: VRAM, freier RAM, Geschwindigkeit und ob der Text derselbe ist wie in der ersten Zeile für dieses Modell. Measure funktioniert mit jeder Engine, die das Panel erreicht; Schichten verschieben geht nur mit Gufo 0.37.0, gebaut mit dem Patch in [`engine/gufo-residency`](../../../engine/gufo-residency) und gestartet mit `GUFO_RESIDENCY_DIR`. Der Tab findet diesen Ordner über den laufenden Prozess, du musst also nichts konfigurieren. `GUFO_RESIDENCY_MOVABLE` legt fest, wie viele der letzten Schichten sich verschieben lassen. Die Gewichte verschiebbarer Schichten sieht das Panel nicht: Der Tab sagt, wie viele es sind, und die anderen Tabs können sie weder lesen noch bearbeiten, solange die Steuerung eingeschaltet ist.

Wenn du für die Speichersteuerung einen Button **Turn on** / **Turn off** haben willst, leg `partial_load/motor.json` mit deinen eigenen Befehlen an, die die Engine mit und ohne sie neu starten:

```json
{
  "ligar": ["systemctl", "restart", "my-engine-residency"],
  "desligar": ["systemctl", "restart", "my-engine"],
  "aviso": "The model reloads and stops answering for a while."
}
```

`ligar` ist ein, `desligar` ist aus, und `aviso` ist der Text, der vor der Bestätigung angezeigt wird. Jeder Befehl ist eine Liste von Argumenten, läuft als root ohne Shell und muss zurückkehren, sobald der Neustart läuft. Die Datei ist optional.

**Expertennutzung.** Hier siehst du, ob bei dem, was du das Modell fragst, wenige Experten den Großteil der Arbeit erledigen. Das Aufzeichnen braucht dieselbe gepatchte Engine.

1. Klick auf **Record**, benutze das Modell wie gewohnt und klick dann auf **Stop**. Wenn du nur aufzeichnen willst, starte die Engine mit `GUFO_RESIDENCY_MOVABLE=0`.
2. Gib der Aufzeichnung einen Namen und klick auf **Save**. Sie landet in `partial_load/rastros/` und wird sofort analysiert. **Analyze** wiederholt die Analyse mit anderen Cache-Größen und funktioniert auch ohne die gepatchte Engine.
3. Lies die Zahlen nach ihrer Kennzeichnung:
   - **measured** (gemessen): welchen Anteil der Arbeit die meistbenutzten Experten jeder Schicht erledigen, wie viele verschiedene Experten jede Schicht benutzt hat, und dasselbe pro Anfrage. „Chosen beforehand“ (vorab gewählt) wählt die Experten anhand der ersten Hälfte der Anfragen aus und prüft sie an der zweiten.
   - **estimated** (geschätzt): eine Simulation, die nur N Experten pro Schicht im Speicher hält und den Rest von der Festplatte liest. Sie liefert Fehlzugriffe pro Token, frei gewordenen VRAM und Lesezeit pro Token. Tatsächlich verschoben wird nichts. Für die Lesezeit füllst du **Disk read per expert** aus oder klickst auf **Measure the disk**.

**Skelett (Sparse-GGUF).** Eine Kopie der GGUF-Datei, in der die großen quantisierten Tensoren leer bleiben: gleiche scheinbare Größe, sehr wenig Platz auf der Festplatte. Die Engine lädt sie schnell, und jeder leere Tensor zählt als null, bis du seine Gewichte hineinholst.

1. Öffne bei laufendem vollständigem Modell **Create a skeleton** und klick auf **Find the ones the engine converts**. Manche Engines konvertieren bestimmte Tensoren beim Laden. Deren Rohbytes liegen dann nie auf der GPU, und sie später zu füllen hätte keine Wirkung. Sie kommen in die Liste **Stay real** und werden vollständig kopiert.
2. Füll **Real model** und **Destination folder** aus und klick auf **Create skeleton**. Das liest und schreibt nur auf der Festplatte. Quantisierte Tensoren ab 1 MB bleiben leer; die Grenze kannst du ändern. Lass das echte Modell, wo es ist: Beim Hineinholen und Wiederherstellen wird daraus gelesen.
3. Starte deine Engine mit ihrem normalen Befehl, aber mit der Skelettdatei statt des Modells. Das Panel nimmt dir das nicht ab. Läuft mehr als eine Engine, wähle diese in der Prozessauswahl des **Weight editor** aus.
4. Klick auf **Pull everything** oder wähle Schichten und eine Tensorart und klick auf **Pull**. **Empty** macht das Gegenteil. Das Raster zeigt, welche Teile gefüllt sind. Wenn du einen Teil hineinholst oder leerst, den du bearbeitet hattest, geht die Änderung verloren; der Tab fragt vorher nach.

Grenzen:

- Einen Teil zu leeren schaltet ab, was er tut. VRAM wird dadurch nicht frei: Die Engine reserviert den ganzen Platz beim Laden.
- Ein Tensor, den die Engine bei Bedarf aus der Datei liest, wird in der Skelettdatei selbst gefüllt. Er belegt also Platz auf der Festplatte und bleibt auch nach einem Neuladen gefüllt. Alles, was auf die GPU geholt wurde, ist wieder leer, wenn die Engine neu lädt.
- Wenn du ein Skelett neu erstellst, während eine Engine es benutzt, starte diese Engine neu, bevor du etwas hineinholst.
