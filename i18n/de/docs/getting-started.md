[English](../../../docs/getting-started.md) · [中文](../../zh/docs/getting-started.md) · [हिन्दी](../../hi/docs/getting-started.md) · [Español](../../es/docs/getting-started.md) · [العربية](../../ar/docs/getting-started.md) · [Hrvatski](../../hr/docs/getting-started.md) · [Български](../../bg/docs/getting-started.md) · [Italiano](../../it/docs/getting-started.md) · **Deutsch**

# Erste Schritte

Zurück zur [Dokumentation](README.md).

## Was du brauchst

- Linux und root. Der Server liest und schreibt den Speicher eines anderen Prozesses.
- Python 3 mit `venv`.
- Ein GGUF-Modell, das bereits geladen ist: von [Gufo](https://github.com/gufo-org/gufo) auf der GPU oder von `llama-server` aus [llama.cpp](https://github.com/ggml-org/llama.cpp) auf der GPU (mit Vulkan getestet) oder der CPU. Der größte Teil der Arbeit fand mit Gufo 0.42 und Qwen4-35B-A3B Q8_0 statt; [einige Tools funktionieren nur dort](../README.md#grenzen). Auf der CPU starte `llama-server` mit `--no-repack`; der Button **Make editable** braucht `gdb`.
- `iptables` und `ss`. Damit hält der Server andere Programme vom Modell fern, während es bearbeitet wird.

Nur für einzelne Tools:

| Tool | Braucht zusätzlich |
|---|---|
| K-Quants (Q4_K, Q5_K...) und Q4_0 bis Q5_1 bearbeiten | `libggml-base.so` von llama.cpp |
| Im Weight editor sehen, welche Experten eine Frage benutzt hat | `gdb` |
| Pulse und die beiden Trace-Tabs | `gdb` und einen C-Compiler (`gcc` oder `clang`) |
| Debugger | Gufo, gebaut mit [diesem Patch](../../../engine/gufo-debugger) |
| Partial load: Schichten verschieben, Experten aufzeichnen | Gufo, gebaut mit [diesem Patch](../../../engine/gufo-residency) |
| Trace-Tabs, Agent sandbox | `systemd` |
| Agent sandbox | Ein Agentenprogramm |

## Installieren

```sh
git clone https://github.com/Aero-by-AI/live-weights
cd live-weights
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Starten

Lade zuerst dein Modell. Dann:

```sh
sudo venv/bin/python -u live_weights_server.py
```

Das Panel läuft auf Port 8198. Bei `llama-server` liest das Panel den Port aus der Kommandozeile der Engine (8080, wenn keiner angegeben ist). Bei Gufo wird die API des Modells auf `127.0.0.1:8091` erwartet; wenn deine woanders liegt, ändere `MODELO_API` in `live_weights_server.py` und `PORTA_MODELO` in `sandbox.py`.

## Wer bearbeiten darf

Dieser Teil überrascht viele. Ein Browser **auf demselben Rechner wie das Modell kann ansehen, aber nicht bearbeiten**. Dort könnte das Modell selbst als Agent laufen, deshalb geht der Server bei lokalen Anfragen nicht davon aus, dass sie von dir kommen. Auch ein SSH-Tunnel zählt als lokal.

Es gibt zwei Wege zum Bearbeiten:

1. **Von einem anderen Rechner aus.** Gib dessen Netzwerk beim Start des Servers frei und öffne dann von dort `http://MACHINE:8198/`:
   ```sh
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py
   ```
   Jeder andere Rechner in den eingetragenen Netzwerken kann bearbeiten, ohne Passwort. Trag nur Netzwerke ein, denen du vertraust, oder eine einzelne Adresse wie `192.168.1.20/32`.
2. **Aus einem Skript auf demselben Rechner,** mit dem Eigentümerschlüssel. Siehe die [API-Anleitung](api.md#wer-was-aufrufen-darf).

Standardmäßig kann sich nur der Rechner selbst verbinden. Nach einer frischen Installation kannst du dich also umsehen, ohne etwas zu verändern.

## Deine erste Änderung

1. Öffne das Panel auf dem anderen Rechner. Die Kopfzeile zeigt das Modell, wie viele Tensoren sich bearbeiten lassen und was gerade bearbeitet ist.
2. Schreib im **Weight editor** unter **Test on the model** eine Frage und stell sie. Merk dir die Antwort.
3. Tipp `ffn_down_shexp` in den Filter und wähle eine Schicht in der Mitte des Modells.
4. Wähle **multiply by**, `0.5`, auf **whole tensor**, und klick auf **Apply**.
5. Stell dieselbe Frage noch einmal. Neu laden ist nicht nötig.
6. Klick auf **Undo** oder **Restore this tensor**. Die Kopfzeile sollte 0 bearbeitete Tensoren anzeigen.

Solange irgendein Gewicht von der Datei abweicht, erreichen andere Programme auf dem Rechner das Modell nicht. Kurz nachdem alles wiederhergestellt ist, öffnet sich der Port wieder.

## Rückgängig machen, immer

| Du willst | Benutze |
|---|---|
| Einen Schritt zurückgehen | **Undo**. Es merkt sich die letzten 40 Operationen, jeweils bis zu 256 MB |
| Einen Tensor zurücksetzen | **Restore this tensor** |
| Alles zurücksetzen | **Restore all** |
| Prüfen, ob alles zurückgesetzt ist | **Check restore** im Weight editor. Zeigt Gewichte, Antworten des Modells und gespeicherten Zustand des Panels getrennt an. Für die Antworten vor dem Bearbeiten einmal auf **Save reference** klicken |
| Von vorn anfangen, egal was passiert ist | Lade das Modell neu. Änderungen existieren nur in seinem Speicher |

In die GGUF-Datei wird nur geschrieben, wenn du **Export to the GGUF** benutzt.

## Dauerhaft laufen lassen

[`deploy/live-weights.service`](../../../deploy/live-weights.service) ist ein Beispiel für eine systemd-Unit. Pass die Pfade und `PESOS_REDES` an, kopiere sie nach `/etc/systemd/system/` und aktiviere sie.

## Einstellungen

| Variable | Standard | Bedeutung |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Netzwerke, die das Panel öffnen dürfen, durch Kommas getrennt |
| `PESOS_GGML` | nicht gesetzt | Pfad zur `libggml-base.so`. Sie kann auch in `lib/` liegen |
| `PESOS_SKILL` | `skill/SKILL.md` | Anweisungen, die der Agent in der Sandbox bekommt |
| `PESOS_AGENTE` | `claude` im PATH | Agentenprogramm, das in der Sandbox läuft |
| `PESOS_API` | `http://127.0.0.1:8198/api/` | Wo `mcp_server.py` das Panel findet |
| `PESOS_EXPORTS` | `exports/` | Wohin exportierte Kopien des Modells kommen |
| `LIVE_WEIGHTS_URL` | nicht gesetzt | Adresse der Engine, wenn das Panel sie nicht über ihren eigenen Port erreicht (ein Container, ein anderer Rechner). Läuft der Prozess der Engine nicht auf diesem Rechner, kannst du Fragen stellen, aber nichts bearbeiten |
| `LIVE_WEIGHTS_START` | nicht gesetzt | Befehl, der das Modell startet, etwa `systemctl start my-model`. **Prepare for editing** führt ihn aus, wenn das Modell nicht läuft. Ohne ihn startest du das Modell selbst |
| `LIVE_WEIGHTS_MODEL` | nicht gesetzt | Modellname, der an die Engine geschickt wird, statt des von ihr gemeldeten |
| `LIVE_WEIGHTS_API_KEY` | nicht gesetzt | API-Schlüssel der Engine, falls sie einen verlangt |
| `HF_TOKEN` | nicht gesetzt | Hugging-Face-Token für zugangsbeschränkte Modelle in **Fine-tune changes**. Es wird nur an huggingface.co gesendet |

Weiter geht es mit: [Was jeder Tab tut](tabs.md).
