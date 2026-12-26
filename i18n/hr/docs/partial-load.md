[English](../../../docs/partial-load.md) · [中文](../../zh/docs/partial-load.md) · [हिन्दी](../../hi/docs/partial-load.md) · [Español](../../es/docs/partial-load.md) · [العربية](../../ar/docs/partial-load.md) · **Hrvatski** · [Български](../../bg/docs/partial-load.md) · [Italiano](../../it/docs/partial-load.md) · [Deutsch](../../de/docs/partial-load.md)

# Djelomično učitavanje

Kako koristiti karticu **Partial load**. Natrag na [README](../README.md).

Kartica ima tri bloka. Prva dva za svoje glavne funkcije trebaju engine sa zakrpom; treći, **Skeleton** (kostur), ne treba. Kostur je rijetki (sparse) GGUF.

> [!NOTE]
> Zakrpa postoji samo za Gufo 0.37.0 s modelom Qwen3.8-Flash-Next, na kojem je ova kartica izrađena. S modelom Qwen4 karticu još nismo koristili.

Na stvarnom je engineu, na jednom računalu, pokrenuto sljedeće: blok za VRAM i RAM (osam premještenih slojeva oslobodilo je 12.8 GiB VRAM-a, s istim tekstom u svakom mjerenju), snimanje i analiza korištenja eksperata (uključujući dva istodobna razgovora) te stvaranje kostura, koji je ispao identičan onome iz ranijeg samostalnog pokretanja, u kojem je povlačenje svih slojeva dalo odgovore cijelog modela. Povlačenje i pražnjenje kroz karticu zasad su radili samo u testovima, s lažnim engineom.

**VRAM i RAM.** Postavite **Layers in VRAM** i kliknite **Apply**: zadnji slojevi sele se u RAM, ili natrag, dok model ostaje učitan. **Measure** generira 200 tokena s utvrđenim pitanjem i u tablicu dodaje redak s VRAM-om, slobodnim RAM-om, brzinom i podatkom je li tekst isti kao u prvom retku za taj model. Measure radi sa svakim engineom do kojeg panel može doći; za premještanje slojeva potreban je Gufo 0.37.0 izgrađen sa zakrpom iz [`engine/gufo-residency`](../../../engine/gufo-residency) i pokrenut s `GUFO_RESIDENCY_DIR`. Kartica tu mapu pronalazi iz pokrenutog procesa, pa ne treba ništa podešavati. `GUFO_RESIDENCY_MOVABLE` određuje koliko se zadnjih slojeva može premještati. Panel ne vidi težine premjestivih slojeva: kartica kaže koliko ih je, a druge ih kartice ne mogu čitati ni mijenjati dok je upravljanje uključeno.

Ako za upravljanje memorijom želite gumb **Turn on** / **Turn off**, stvorite `partial_load/motor.json` s vlastitim naredbama koje ponovno pokreću engine s njim i bez njega:

```json
{
  "ligar": ["systemctl", "restart", "my-engine-residency"],
  "desligar": ["systemctl", "restart", "my-engine"],
  "aviso": "The model reloads and stops answering for a while."
}
```

`ligar` znači uključiti, `desligar` isključiti, a `aviso` je tekst koji se prikazuje prije nego što potvrdite. Svaka je naredba popis argumenata, izvodi se kao root bez ljuske i mora završiti čim je ponovno pokretanje u tijeku. Datoteka nije obavezna.

**Korištenje eksperata.** Ovo pokazuje obavlja li nekoliko eksperata većinu posla u onome što pitate model. Za snimanje je potreban isti engine sa zakrpom.

1. Kliknite **Record**, koristite model kao i inače, a zatim kliknite **Stop**. Ako želite samo snimati, pokrenite engine s `GUFO_RESIDENCY_MOVABLE=0`.
2. Snimci dajte naziv i kliknite **Save**. Odlazi u `partial_load/rastros/` i odmah se analizira. **Analyze** ponavlja analizu s drugim veličinama predmemorije i radi bez enginea sa zakrpom.
3. Brojeve čitajte prema oznaci:
   - **measured** (izmjereno): koliki dio posla obavljaju najkorišteniji eksperti svakog sloja, koliko je različitih eksperata svaki sloj koristio i isto to po zahtjevu. "Chosen beforehand" (odabrano unaprijed) bira eksperte na prvoj polovici zahtjeva i provjerava ih na drugoj.
   - **estimated** (procijenjeno): simulacija koja u memoriji drži samo N eksperata po sloju, a ostale čita s diska. Daje promašaje po tokenu, oslobođeni VRAM i vrijeme čitanja po tokenu. Ništa se zapravo ne premješta. Za vrijeme čitanja ispunite **Disk read per expert** ili kliknite **Measure the disk**.

**Kostur (rijetki GGUF).** Kopija GGUF-a u kojoj su veliki kvantizirani tenzori ostavljeni praznima: ista prividna veličina, vrlo malo diska. Engine ga brzo učitava, a svaki se prazan tenzor računa kao nula dok u njega ne povučete težine.

1. Dok cijeli model radi, otvorite **Create a skeleton** i kliknite **Find the ones the engine converts**. Neki enginei pri učitavanju pretvaraju određene tenzore, pa sirovi bajtovi nikad nisu na GPU-u i kasnije punjenje ne bi imalo učinka. Oni idu na popis **Stay real** i kopiraju se u cijelosti.
2. Ispunite **Real model** i **Destination folder** i kliknite **Create skeleton**. To samo čita i piše na disk. Kvantizirani tenzori od 1 MB naviše ostaju prazni; granicu možete promijeniti. Stvarni model ostavite gdje jest: povlačenje i vraćanje čitaju iz njega.
3. Pokrenite svoj engine uobičajenom naredbom, ali usmjerenom na datoteku kostura umjesto na model. Panel to ne radi umjesto vas. Ako radi više od jednog enginea, odaberite ovaj u izborniku procesa u kartici **Weight editor**.
4. Kliknite **Pull everything**, ili odaberite slojeve i vrstu tenzora i kliknite **Pull**. **Empty** radi obrnuto. Mreža pokazuje koji su dijelovi puni. Povlačenje ili pražnjenje dijela koji ste izmijenili odbacuje izmjenu, a kartica najprije pita.

Ograničenja:

- Pražnjenje dijela isključuje ono što on radi. Ne oslobađa VRAM: engine pri učitavanju rezervira cijeli prostor.
- Tenzor koji engine po potrebi čita iz datoteke puni se u samoj datoteci kostura, pa zauzima prostor na disku i ostaje pun nakon ponovnog učitavanja. Sve što je povučeno na GPU opet je prazno kad se engine ponovno učita.
- Ako ponovno stvorite kostur dok ga engine koristi, prije povlačenja ponovno pokrenite taj engine.
