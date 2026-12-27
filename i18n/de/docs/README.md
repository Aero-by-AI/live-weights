[English](../../../docs/README.md) · [中文](../../zh/docs/README.md) · [हिन्दी](../../hi/docs/README.md) · [Español](../../es/docs/README.md) · [العربية](../../ar/docs/README.md) · [Hrvatski](../../hr/docs/README.md) · [Български](../../bg/docs/README.md) · [Italiano](../../it/docs/README.md) · **Deutsch**

# Dokumentation

Fang hier an, wenn du live-weights benutzen, per Skript steuern oder ändern willst. Worum es bei dem Projekt geht, steht in der [Haupt-README](../README.md).

| Anleitung | Lies sie, um |
|---|---|
| [Erste Schritte](getting-started.md) | das Tool zu installieren, das Panel zu öffnen und eine erste Änderung zu machen und wieder zurückzunehmen |
| [Die Tabs](tabs.md) | zu erfahren, was jeder Tab tut, Schritt für Schritt, und was er eingeschaltet lässt |
| [So funktioniert es](internals.md) | zu verstehen, wie ein laufendes Modell gefunden, bearbeitet und zurückgesetzt wird |
| [HTTP-API, Kommandozeile und MCP](api.md) | das Tool aus einem Skript zu steuern oder einen Agenten anzubinden |
| [Fehlerbehebung](troubleshooting.md) | eine Fehlermeldung nachzuschlagen |
| [Den Code ändern](development.md) | einen Tab hinzuzufügen, die Tests auszuführen |
| [Was jede Datei tut](files.md) | dich im Repository zurechtzufinden |

Zu einzelnen Tools:

- [Partial load](partial-load.md)
- [Die 16 Regeln der minimalen Änderung](minimal-edit-rules.md)
- [Schicht-Breakpoints für Gufo](../../../engine/gufo-debugger/README.md) und [ihr Protokoll](../../../engine/gufo-debugger/PROTOCOL.md)
- [Attention-Aufzeichnung, abgeschaltete Köpfe und Zustandsschub für Gufo](../../../engine/gufo-capture/README.md)
- [Schichten verschieben und die Expertennutzung aufzeichnen](../../../engine/gufo-residency/README.md)
- [Layer Spy](../../../engine/layer-spy/README.md)
- [Beispiel: eine Antwort austauschen](../../../examples/answer-swap/README.md)
- [Beispiel: Das Modell wählt eine Änderung an seinen eigenen Gewichten](../../../examples/self-edit/README.md)

## Begriffe

| Begriff | Bedeutung |
|---|---|
| Tensor | Ein benannter Block von Gewichten, zum Beispiel `blk.20.ffn_down_shexp.weight`. `blk.20` ist Schicht 20 |
| Zeile, Spalte, Block | Position innerhalb eines Tensors. In Experten-Tensoren ist jeder Block ein Experte |
| Experte | Eines der kleinen Netze einer Schicht in einem Mixture-of-Experts-Modell. Ein Router wählt für jedes Wort ein paar davon aus |
| Richtung | Eine Liste von Zahlen, eine pro Dimension des Modellzustands. Sie zu entfernen heißt, dass die Schicht nicht mehr entlang dieser Richtung schreibt |
| Stärke | Wie weit eine Änderung entlang einer Richtung geht. 0 ist keine Änderung, 1 ist Ablation, 2 ist Spiegelung |
| Ablation | Eine Richtung aus dem entfernen, was eine Schicht schreibt. Bei Stärke 2 wird die Richtung stattdessen umgekehrt: Spiegelung |
| Verstärkung | Das Gegenteil: Die Schicht schreibt mehr entlang der Richtung |
| Zufallskontrolle | Dieselbe Änderung mit einer zufälligen Richtung oder zufälligen Zahlen. Ein Effekt, den auch die Kontrolle zeigt, ist kein Effekt |
| Wiederherstellen | Die ursprünglichen Bytes aus der GGUF-Datei zurückkopieren |
