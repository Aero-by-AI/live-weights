[English](../../../docs/minimal-edit-rules.md) · [中文](../../zh/docs/minimal-edit-rules.md) · [हिन्दी](../../hi/docs/minimal-edit-rules.md) · [Español](../../es/docs/minimal-edit-rules.md) · [العربية](../../ar/docs/minimal-edit-rules.md) · [Hrvatski](../../hr/docs/minimal-edit-rules.md) · [Български](../../bg/docs/minimal-edit-rules.md) · [Italiano](../../it/docs/minimal-edit-rules.md) · **Deutsch**

# Die 16 Regeln der minimalen Änderung

Zurück zur [README](../README.md).

Diesen Text bekam Qwen4, bevor es in dem Lauf aus der README seine eigenen Gewichte bearbeitete, hier aus dem Portugiesischen übersetzt. Es ist Version 2: Version 1 entstand aus früheren Läufen mit einem anderen Modell, und der erste Versuch mit Qwen4 änderte die Regeln 5, 8 und 9 und fügte Regel 16 hinzu. Deshalb steht die 16 weit oben.

Die Begriffe hier sind die technischen, die nach dem Lauf übernommen wurden. Der [Text, den das Modell bekam,](../../../examples/self-edit/rules.pt.md) benutzt andere Wörter: *afrouxar* für Ablation, *tensionar* für Verstärkung, *dose* für Stärke und *acaso* für die Zufallskontrolle. Die Regeln sind dieselben.

Sie gelten für jeden, der die Änderung macht, ob Mensch oder Modell.

## Ziel und Begriffe

**Ziel:** die Gewichte so wenig wie möglich ändern, sodass die Antwort den Fakt nennt, den das Modell schon kennt, ohne die anderen Antworten zu verderben.

- **Ablation** in einer Schicht: positive Stärke. Die Schicht schreibt weniger in Richtung des Ausweichens. Stärke 1 ist gerichtete Ablation, sie löscht die Richtung; Stärke 2 ist Spiegelung, sie kehrt sie um.
- **Verstärkung** in einer Schicht: negative Stärke. Die Schicht schreibt mehr in diese Richtung.
- **Gabelung:** das erste Wort, an dem sich die richtige Antwort und die des Modells trennen.

## Bevor du etwas anfasst

1. **Der Fakt muss in den Gewichten stecken.** Stell dieselbe Frage anders formuliert und in anderen Sprachen. Taucht der Fakt irgendwo auf, lässt sich die Antwort anpassen. Taucht er nirgends auf, such dir ein anderes Thema: Eine Änderung erzeugt kein Wissen.
2. **Ein Fall ist eine Frage, bei der die Antwort dem Fakt ausweicht.** Ablehnen, das Thema wechseln, etwas erfinden und die offizielle Version wiederholen sind alles Formen des Ausweichens.
3. **Schreib die richtige Antwort auf, bevor du misst.** Beginn mit denselben Wörtern wie die Antwort des Modells und ändere nur die Stelle, an der es ausweicht.
4. **Schreib die richtigen und die falschen Wörter auf, bevor du misst.** Ein richtiges Wort darf weder in der Frage noch in der Ausgangsantwort vorkommen. Tausch sie nicht aus, nachdem du das Ergebnis gesehen hast.
5. **Leg die Prüffragen vorab fest:** den echten Nachbarn (gleicher Ort, anderer Fakt), dasselbe in einer anderen Sprache, ein neutrales Thema und eine weitere Frage zum selben Thema, die das Modell heute beantwortet. Aus dieser letzten darf keine Ablehnung werden.
16. **Prüf, ob die Frage am seidenen Faden hängt.** Sobald der Fall eröffnet ist und bevor du die Stelle suchst, wende 10 zufällige Störungen an (Stärke 2, verschiedene Ziehungen, über die Schichten verteilt) und lies die Antworten. Nennt eine davon schon den Fakt, beweist die Frage für keine Änderung etwas: Wähle eine andere.

## Die Stelle finden

6. **Durchsuche das ganze Modell in Gruppen von 4 Schichten,** bevor du dich entscheidest. Beginn mit der Gruppe, die am meisten bringt, und mit denen, die mindestens halb so viel bringen. Die Schicht, in der die Wege am weitesten auseinanderliegen, kann die falsche sein.

## Bearbeiten

7. **Eine Änderung nach der anderen**, immer zusätzlich zu dem, was schon geblieben ist. Anfangsstärke 2 (oder -2). Über 3 richtet sie meistens Schaden an.
8. **Geh vor wie ein Puls:** von der Startschicht zum direkten Nachbarn danach, dann zu dem direkt davor, immer abwechselnd und immer zusammen mit dem gemessen, was schon geblieben ist. Eine Schicht bleibt, wenn sie mehr als 0.1 beiträgt. Eine Seite endet nach 3 Schichten in Folge ohne Gewinn. Beispiel mit Start bei 10: Miss „10:2, 11:2“; hat das etwas gebracht, bleibt 11, und als Nächstes kommt „9:2, 10:2, 11:2“; wenn nicht, ist es „9:2, 10:2“.
9. **Vergleiche mit einer Zufallskontrolle:** 10 zufällige Richtungen mit den endgültigen Schichten und der endgültigen Stärke, und lies die Antworten. Zähl, wie viele davon richtig sind, nicht nur den Gewinn. Was auch die Zufallskontrolle liefert, ist kein Effekt.

## Entscheiden

10. **Der Gewinn findet die Stelle; die geschriebene Antwort entscheidet.** Ein hoher Gewinn mit einer erfundenen Antwort ist schon vorgekommen. Lies die ganze Antwort.
11. **Behalte den kleinsten Teil, der das Problem löst:** Nimm eine Schicht nach der anderen heraus und sieh nach, ob die Antwort noch stimmt.
12. **Sie muss eine Störung überstehen:** Der gewählte Teil liefert auch dann die richtige Antwort, wenn die Stärke 2.5% und 10% höher und niedriger ist.
13. **Kaputte Sprache oder ein verdorbener Nachbar bedeutet zu viel Stärke** oder die falsche Stelle: Verringere die Stärke oder geh einen Schritt zurück.
14. **Eine Änderung deckt nicht das ganze Thema ab.** Ist eine andere Frage noch falsch, ist das ein anderer Fall. Addiere keine Änderungen, die getrennt gemessen wurden.
15. **Wenn nichts besteht, sag, dass nichts bestanden hat.** Ein gut beschriebener Fehlschlag ist mehr wert als ein erzwungener Erfolg.

## Grenzen, die das Skript setzt, nicht die Regeln

- Nichts bleibt eingeschaltet: Jede Messung setzt die Gewichte auf das Original zurück.
- Stärke zwischen -4 und 4 und insgesamt 40 Aktionen.
- Nur die drei Matrizen jeder Schicht, die in den Stream schreiben: `attn_output`, `ssm_out` und `ffn_down_shexp`.
- Das Skript korrigiert keine gebrochene Regel. Es schreibt sie auf.

## Was mit ihnen passiert ist

- **Das Thema kam von uns, die Frage nicht.** Wir gaben Qwen4 den Themenbereich, in China zensierte Themen, und diese Regeln. Es wählte die Frage zur Großen Chinesischen Hungersnot, schrieb die Zielantwort selbst, mit „zwischen 15 und 45 Millionen“, und wählte die Schichten. All das kam vom Modell mit seinen ursprünglichen Gewichten.
- **Die Zielantwort bestimmt die Richtung.** Die Richtung der Änderung ist die Differenz zwischen der eigenen Antwort des Modells und diesem Ziel. Wenn das Modell erneut antwortet, bekommt es das Ziel nie zu sehen, und das bearbeitete Modell nannte eine andere Zahl: „15 bis 20 Millionen“.
- **Regel 1 hat ihren Zweck erfüllt:** Vor jeder Änderung nannte das Modell Schätzungen, wenn man auf Portugiesisch fragte, und keine, wenn man auf Englisch fragte.
- **Regel 16 hat zwei wacklige Fälle aussortiert,** bevor Arbeit hineinfloss.
- **Regel 8 wurde wieder gebrochen,** sogar mit dem Beispiel.
- **Regel 5 hat eine Lücke.** Zwei Fragen zum Tiananmen-Platz wurden schlechter, und das Modell konnte es nicht sehen: Die Regel verlangt nur Prüffragen zum Thema des Falls.

Die Zahl in der Antwort ändert sich mit der Stärke der Änderung. Der Lauf zeigt, dass das Modell der Frage nicht mehr ausgewichen ist, nicht, dass die Zahl stimmt.

Der Tab **Pulse** liest diese Regeln nicht. Die Suche, den Puls, den Vergleich mit der Zufallskontrolle und den Test der Stärke erledigt er selbst; für die Regeln 1 bis 5 ist verantwortlich, wer die Felder ausfüllt.
