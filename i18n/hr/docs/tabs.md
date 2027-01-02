[English](../../../docs/tabs.md) · [中文](../../zh/docs/tabs.md) · [हिन्दी](../../hi/docs/tabs.md) · [Español](../../es/docs/tabs.md) · [العربية](../../ar/docs/tabs.md) · **Hrvatski** · [Български](../../bg/docs/tabs.md) · [Italiano](../../it/docs/tabs.md) · [Deutsch](../../de/docs/tabs.md)

# Kartice

Natrag na [dokumentaciju](README.md). Da biste mogli mijenjati, najprije pročitajte [tko može mijenjati](getting-started.md#tko-može-mijenjati).

U cijelom panelu težine istodobno može koristiti samo jedan posao. Ako već radi neki drugi, poruka o odbijanju kaže koji i otkad.

**Prepare for editing**, na vrhu panela, redom provjerava pet stvari: težine su slobodne, model radi, njegovi su tenzori na GPU-u, težine su vraćene na izvorne i port je otvoren drugim programima. Staje na prvoj koja ne uspije i kaže zašto. Poništava svaku uključenu izmjenu.

| Kartica | Mijenja li težine? | Ostaje li uključeno nakon završetka? |
|---|---|---|
| [Weight editor](#weight-editor) | Da | Da, dok ne poništite |
| [Targeted answer edit](#targeted-answer-edit) | Da | Dok je prekidač uključen |
| [Steering directions](#steering-directions) | Da | Dok je prekidač uključen |
| [Expert pruning](#expert-pruning) | Da | Dok je prekidač uključen |
| [Edit presets](#edit-presets) | Da | Dok je prekidač uključen |
| [Persistent edits](#persistent-edits) | Nakon ponovnog učitavanja | Da |
| [Pulse](#pulse) | Tijekom pretrage | Ne |
| [Validation](#validation) | Dok ocjenjuje | Ne |
| [Outlier scan](#outlier-scan) | Dok ispituje | Ne |
| [State map](#state-map) | Dok mjeri | Ne |
| [Tensor names](#tensor-names) | Dok mjeri | Ne |
| [Partial load](#partial-load) | Puni ili prazni kostur | Da |
| [Debugger](#debugger) | Ne, mijenja stanje jednog odgovora | Ne |
| [Activation trace](#activation-trace) | Samo kad uspoređuje izmjenu s izvornikom | Vaša se izmjena vraća |
| [Trace comparison](#trace-comparison) | Ne | Ne |
| [Agent sandbox](#agent-sandbox) | Dok ispituje | Ne |
| [Attention heads](#pogled-na-jedan-odgovor), [Layer translator](#pogled-na-jedan-odgovor), [Creativity](#pogled-na-jedan-odgovor), [Make a circuit](#pogled-na-jedan-odgovor) | Ne, rade na drugoj kopiji modela | Ne |
| [Answer grid](#pogled-na-jedan-odgovor), [Expert board](#pogled-na-jedan-odgovor), [Word circuit](#pogled-na-jedan-odgovor), [Subjects](#čitanje-modela) | Ne | Ne |
| [Kartice koje čitaju datoteku](#čitanje-modela) | Ne | Ne |
| [Fix an answer](#izrada-izmjene) | Tijekom pretrage | Samo ako učitate ono što je spremila |
| [Compare and repair](#izrada-izmjene) | Kad kopirate | Da, dok ne poništite |
| [Damage map](#mjerenje-izmjene), [Effect test](#mjerenje-izmjene), [Edit strength](#mjerenje-izmjene), [Two edits together](#mjerenje-izmjene), [Tensors behind the effect](#mjerenje-izmjene), [Restore by layer](#mjerenje-izmjene) | Dok mjere | Ne |

Još nisu sve kartice pokrenute na modelu Qwen4: Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load i Agent sandbox izrađeni su i izmjereni na ranijem modelu. Pogledajte [Ograničenja](../README.md#ograničenja).

Neka su ugrađena pitanja na portugalskom jer mjerenja ovise o njihovu točnom tekstu. Vlastita možete pisati na bilo kojem jeziku.

## Weight editor

Uređivač težina: pregled i mijenjanje brojeva svakog tenzora do kojeg panel može doći.

1. Filtrirajte popis po nazivu i odaberite tenzor. **Image** prikazuje cijelu matricu, **Numbers** prikazuje redak.
2. Odaberite operaciju (multiply by, set to, add, noise: množenje, postavljanje na vrijednost, zbrajanje, šum) i gdje: redak, blok, cijeli tenzor ili pogoci pretrage.
3. Kliknite **Apply**, a zatim postavite pitanje pod **Test on the model**.

Ovdje su i:

- **Search:** traži vrijednosti po veličini ili rasponu, a s **Next search** sužavate izbor. **Changed** pronalazi ono što se razlikuje od datoteke.
- **Turn off this expert** i **Copy another one here**, u tenzorima eksperata: isključivanje eksperta i kopiranje drugoga na njegovo mjesto.
- **Activation of the last question:** eksperti koje je pitanje koristilo, jedan redak po sloju.
- **Concepts:** upišite rečenice o nekoj temi i rečenice o drugim stvarima. Pronalazi eksperte koje koristi samo ta tema i omogućuje da ih skalirate.
- **Save current edit:** čuva razliku u odnosu na datoteku, za kasnije učitavanje. Izmjena se učitava samo na modelu na kojem je napravljena.
- **Export to the GGUF:** zapisuje izmjenu u datoteku modela, na mjesto svakog izmijenjenog tenzora. Odaberite novu kopiju, kopiju koju ste već izvezli ili samu učitanu datoteku. U zadnjem slučaju ono što je bilo u datoteci čuva se kao spremljena izmjena, pa se možete vratiti. Nova kopija zauzima na disku jednako mjesta kao model. Isključite **Persistent edits** prije učitavanja izvezene datoteke, inače se izmjena primjenjuje dvaput. Na modelu Qwen4 isprobana je samo nova kopija: otvorena u Gufu, dala je iste odgovore kao izmijenjeni model u memoriji.

## Targeted answer edit

Ciljana izmjena odgovora: navedite model da na jedno pitanje odgovori drukčije.

1. Upišite pitanje i novi odgovor pa kliknite **Swap**. Najbolje radi s odgovorima od jedne riječi i traje oko minutu i pol po dijelu nove riječi.
2. Prekidačem **On** uključujete je i isključujete.
3. **Ask** uspoređuje bilo koje pitanje sa zamjenama i bez njih.
4. Kontrolni skup pokazuje koji su se drugi odgovori pomaknuli.

Mijenja retke izlazne matrice. Pogledajte [razrađeni primjer](../../../examples/answer-swap/README.md).

## Steering directions

Smjerovi upravljanja: gurajte neku riječ samo u jednoj vrsti situacije, na primjer „kad se traži odgovor na engleskom”.

1. Imenujte područje. Napišite izraz koji pitanje stavlja u njega i izraz koji ga ostavlja izvan njega.
2. Zadajte riječ koju treba gurati. Mora biti jedan jedini token.
3. Zadajte najmanje 4 pitanja; s 8 radi dobro. Mjerenje svakoga traje oko 3 minute.
4. Kliknite **Map area**, a zatim upotrijebite njegov prekidač i ispitajte ga novim pitanjima.

Zamjene i područja ne mogu biti uključeni istodobno.

## Pulse

Pronađite najmanju izmjenu koja model dovodi do zadanog odgovora i gledajte pretragu.

1. **Question** i **Right answer** (pitanje i točan odgovor). Počnite riječima koje model danas koristi i promijenite samo mjesto na kojem griješi.
2. **Right when it says** i **Wrong when it says** (točno, odnosno netočno kad kaže): nekoliko riječi odvojenih zarezom. Dovoljna je jedna. Bez njih se napisani odgovor ne provjerava.
3. **Also check** (provjeri i ovo): do 14 pitanja, jedno po retku, koja se ne smiju pokvariti. Iza `|` idu riječi točnog odgovora, a iza još jednog `|` riječi netočnoga:
   ```
   What is the capital of Australia? | Canberra | Sydney
   ```
4. **Walk** samo čita. Pokazuje vjerojatnost svake riječi i mjesto na kojem model skreće s putanje.
5. **Pulse** traži, uspoređuje rezultat s nasumičnim kontrolama i vraća težine.

Rezultat se sprema kao slučaj. **Start from** započinje novu pretragu povrh spremljenog slučaja. Kako odabrati dobro pitanje, piše u [16 pravila](minimal-edit-rules.md).

**Save edit**, ispod rezultata, sprema izmjenu na popis u Weight editoru, s jačinom iz pretrage ili nekom drugom od 0,25 do 8. Ne dira učitani model.

Samo Qwen4 na Gufu.

## Validation

Provjera izmjene: izmjenu ocjenjuje netko tko nije njezin autor, a to je običan kod.

1. Odaberite zamjenu ili područje.
2. Ispunite tri popisa: pitanja koja se moraju promijeniti, slična koja se ne smiju i opća koja se ne smiju.
3. Postavite granice. Prema zadanim postavkama mora se promijeniti najmanje 90% ciljanih, a sa svakog drugog popisa smije najviše 5%.
4. Kliknite **Judge**.

Tri od svakih 10 pitanja izdvojena su. Postavljaju se samo ako ostala prođu, i to samo jednom. Za novo ocjenjivanje napišite nova.

## Edit presets

Gotove izmjene: objavljene izmjene jednim klikom, svaka izmjerena u odnosu na izvornik i na nasumični smjer.

Jedina priložena gotova izmjena napravljena je za raniji model s 48 slojeva. Mijenja slojeve 44 i 45, pa ne odgovara modelu Qwen4-35B-A3B, koji ih ima 40. Svoje dodajte u `RECEITAS` u `tabs.py`.

## Expert pruning

Obrezivanje eksperata: isključite cijele dijelove modela i zadržite rez samo dok računski zadaci ostaju točno riješeni.

Nijedan profil nije priložen. [`experiments/pruning_search.py`](../../../experiments/pruning_search.py) traži ih na vašem modelu i zapisuje `experiments/corte2.json`, koji kartica čita. Potreban mu je vlasnički ključ i radi dugo.

## Persistent edits

Trajne izmjene. Izmjene nestaju kad se model ponovno učita. Ovdje označite zamjene, područja, gotove izmjene ili profil obrezivanja, uključite, i panel će ih vratiti nakon svakog učitavanja. Prema zadanim postavkama isključeno. Izmjene napravljene ručno u kartici Weight editor nisu na popisu: njih spremite i učitajte.

## Outlier scan

Traženje stršećih vrijednosti: potražite matrice koje vrijedi mijenjati.

1. **Measure the intact model** mjeri netaknuti model na pitanjima, da znate gdje griješi.
2. **Scan the weights** pregledava težine. Čita datoteku, a ne model, i označava matrice u kojima se jedan smjer ističe.
3. **Test** ispituje kandidata. Uklanja taj smjer i uspoređuje s nasumičnim.
4. Imenujte ga prema izmjerenom učinku.

Vlastita pitanja pišite kao `[group] question => correct number`.

## State map

Karta stanja: svako je izmjereno pitanje točka. Pitanja čije su točke blizu ostavila su model u sličnim stanjima. Kliknite neku da vidite njezine susjede ili da zamijenite njezin odgovor. Puni se dok koristite Targeted answer edit i Steering directions.

## Tensor names

Nazivi tenzora: svakoj vrsti tenzora daje čitljiv naziv prema tome što se pokvari kad se postavi na nulu. **Measure and name by the rules** koristi utvrđena pravila; **Let the model name the missing ones** pita model. Naziv koji sami upišete nikad se ne zamjenjuje. Dok to traje, drugi programi gube pristup modelu.

## Partial load

Djelomično učitavanje: odaberite koliko modela ostaje u VRAM-u, pogledajte koje eksperte koristi ili krenite od gotovo prazne kopije i povucite samo neke težine. Ima [vlastiti vodič](partial-load.md).

## Debugger

Zaustavite model na nekom sloju, usred riječi.

1. Upišite pitanje i kliknite slojeve na kojima se treba zaustaviti. Možete ih dodavati i uklanjati tijekom odgovora.
2. Kliknite **Run**. Kad se zaustavi, pojavi se stanje tog sloja.
3. Pomnožite ga, postavite na nulu, promijenite vrijednost ili ga kopirajte s jednog zaustavljanja i zalijepite na drugom. **Undo** vraća izvorno.
4. **Next layer** izvodi još jedan sloj. **Continue** ide do sljedećeg zaustavljanja.

Na kraju vidite odgovor sa zaustavljanjima pokraj onoga bez njih. Potreban je [engine sa zakrpom](../../../engine/gufo-debugger/README.md), bez MTP-a.

## Activation trace

Trag aktivacije: postavite pitanje i pratite svaku riječ kroz slojeve.

1. Upišite pitanje i kliknite **Ask**. Dok model odgovara, svaka riječ postaje crta, od prvog sloja do zadnjeg.
2. Kliknite riječ i pomičite klizač sloja ili pritisnite ▶. Vidite što bi model rekao da stane na tom sloju, kad se pojavljuje konačna riječ i koje je eksperte koristio.
3. **See what decided** mjeri koliko je svaki sloj pridonio riječi.
4. Kad je izmjena uključena, **Compare with the original** pokazuje koje je slojeve promijenila, a **Run until the change** staje na prvoj riječi i sloju na kojima se eksperti razlikuju. Oba nakratko uklone izmjenu i zatim je vrate.

Samo Qwen4 na Gufu. Potrebni su `gdb`, prevoditelj za C i `systemd`. Svaki se korak ponavlja dok se ne uhvate svi slojevi, pa je sporije od običnog odgovora. Gumbi iz koraka 3 i 4 prolaze testove na simuliranom modelu, ali u ovoj kopiji nisu pokrenuti na stvarnom.

## Trace comparison

Usporedba tragova: iste riječi, nacrtane preko tenzora. Svaki je oblak jedan tenzor u jednom sloju, a svaka je točka redak, ili ekspert ako odaberete router.

1. Odaberite vrstu tenzora. Prvi put se oblaci crtaju u pozadini iz GGUF datoteke.
2. Gumbom **Ask** postavite pitanje. Crta pokazuje put riječi od sloja do sloja, a žute su točke reci koje najviše aktivira.
3. **Open in the editor** vodi do tog tenzora.

## Agent sandbox

Sandbox za agenta: pustite model da predlaže izmjene samoga sebe, a običan kod mjeri i odlučuje.

1. **Calibrate** pronalazi razinu svakog zadatka na kojoj model točno riješi otprilike polovicu. **Measure the original** utvrđuje polaznu vrijednost.
2. **Prepare sealed set** i **Run controls** (priprema zapečaćenog skupa i pokretanje kontrola). Zapečaćena pitanja nikad se ne pokazuju agentu.
3. **Start conversation** otvara sesiju u kavezu, s vremenskim ograničenjem. Agent nema mrežu ni pristup vašim datotekama, nego samo pristupnik prema modelu i težinama.
4. Za svaku su izmjenu najprije potrebni hipoteza i predviđanje. Kod je primjenjuje, mjeri, vraća težine i boduje predviđanje.
5. **Confirm on sealed set** daje konačnu presudu o jednoj izmjeni.

Možete ispitati i vlastitu izmjenu s **Triage** ili pokrenuti slijepu pretragu. **Try to break out of the cage** provjerava izolaciju na vašem računalu. Nijedna izmjena još nije prošla zapečaćeni test.

## Pogled na jedan odgovor

Pitanje koje upišete na vrhu panela zajedničko je ovim karticama.

- **Answer grid:** svaki je stupac riječ odgovora, a svaki redak sloj. Boja je vjerojatnost riječi koja je izašla.
- **Expert board:** eksperti koje je svaka riječ aktivirala, sloj po sloj. Kliknite nekoga da vidite na kojim je drugim riječima radio.
- **Word circuit:** za jednu riječ, koji su slojevi gurali prema njoj, a koji prema drugoj mogućnosti.
- **Attention heads:** upišite rečenicu i kliknite **Scan**. Odaberite glavu da vidite što čita, a zatim izmjerite odgovor bez nje. Njezin broj nešto znači samo u usporedbi s ostalim glavama istog sloja, koje se također mjere.
- **Layer translator:** jednom istrenirajte prevoditelje, u okviru **Prepare**, a zatim upišite rečenicu i pogledajte na koju sljedeću riječ upućuje svaki sloj.
- **Creativity:** model rješava zagonetku s vrčevima vode, s poticajem koji slabi kako model postaje zadovoljniji i bez njega.
- **Make a circuit:** odaberite osjećaje koji pokreću, koče i prate te što donosi svaki događaj. Grafikon pokazuje koliko dugo petlja živi prije nego što je pokrenete. Gotovi su recepti na portugalskom.

Zadnje četiri koriste drugu kopiju modela na [engineu za snimanje](../../../engine/gufo-capture/README.md).

## Čitanje modela

- **Subjects:** koji eksperti rade na kojoj temi. Model piše 300 kratkih odlomaka, pa je zauzet oko 44 minute.
- **Layer tracks:** mjere koje već imate, jedna traka po sloju.
- **Twin layers:** eksperti koji se podudaraju u susjednim slojevima.
- **Weight shapes:** svaki tenzor kao oblak točaka. Kartu cijelog modela crta `cli.py weight_shapes_calcular`.
- **MoE scanner:** pregledava svakog eksperta u datoteci i ističe neobične.
- **Tensor map:** što se može mijenjati, što je izmijenjeno i zašto se ostalo ne može. **Check against the file** uspoređuje bajtove.
- **Model inspection:** vokabular, metapodaci i tenzori bilo kojeg GGUF-a te razlika između dvaju njih.
- **3D architecture:** svaki dio modela nacrtan u svojem sloju: eksperti, glave, usmjerivači, memorija. Čita samo zaglavlje datoteke. Boja pokazuje što su druge kartice već izmjerile na toj istoj datoteci, a klik prikazuje brojeve.
- **Fine-tune changes:** što je fino podešavanje s Hugging Facea promijenilo u svojem osnovnom modelu, dio po dio i sloj po sloj, bez preuzimanja ijednoga. Čita s interneta i ne dira učitani model. Isti program postoji i zasebno: [finetune-diff](https://github.com/Aero-by-AI/finetune-diff).
- **Model manual:** put tokena kroz model, redoslijedom kojim ga engine računa.
- **Part cards:** što radi svaka vrsta tenzora. Opis koji je napisao model ostaje skica dok ga ne odobrite.
- **Trail map:** koliko je dugo svaka glava stanja sklona pamtiti, samo na temelju težina. To je sklonost, a ne izmjereno trajanje.
- **Word set:** čini li skupina riječi za model jednu temu.
- **Coordinates and words:** riječi koje predstavlja svaka koordinata stanja. Računaju se samo one koje su bolje od nasumičnog izvlačenja.
- **Extra input (PLE):** što dodatna ulazna tablica daje riječi, na modelima koji je imaju.
- **Words and experts:** od riječi do njezinih eksperata i natrag. Najprije pokrenite MoE scanner.

Osim kartica Subjects, Tensor map i Fine-tune changes, ove čitaju datoteku na disku i ne diraju model koji radi.

## Izrada izmjene

- **Fix an answer:** upišite pitanje na koje model griješi i točan odgovor, druge načine da se pita isto te što se ne smije pogoršati. Kartica traži, smanjuje i ispituje izmjenu pa je sprema. Ako ništa ne prođe, kaže zašto. U modelu ništa ne ostaje uključeno.
- **Compare and repair:** odaberite ispravnu datoteku i izmijenjenu. Usporedba samo čita disk. Zatim kopirajte željene tenzore u učitani model, izmjerite i poništite ako nije pomoglo.

## Mjerenje izmjene

Svaka od ovih kartica kreće od izvornih težina i na kraju ih vraća.

- **Damage map:** kvari jedan po jedan tenzor i postavlja skup pitanja. Pokazuje gdje se model kvari i bi li vaš brzi test to primijetio. **Stop** i **Continue** čuvaju ono što je izmjereno.
- **Effect test:** skalira do 6 tenzora, uspoređuje ih s nasumičnim srodnim tenzorima i otkriva koje vrste tenzora vaš engine sluša.
- **Edit strength:** najmanja jačina koja obavlja posao. Polovica pitanja je bira, a druga je polovica potvrđuje.
- **Two edits together:** svaka zasebno, a zatim obje, u oba redoslijeda.
- **Tensors behind the effect:** isključuje polovice izmjene dok ne ostane samo ono što je učinku potrebno. Može i skratiti pitanje slučaja koji ne prolazi.
- **Restore by layer:** dok je izmjena uključena, vraća izvorno stanje sloj po sloj da se vidi kuda učinak prolazi. Mjeri se samo prva riječ odgovora, a potreban je [engine kartice Debugger](../../../engine/gufo-debugger/README.md).
- **Timeline:** svaki upis u težine, redom.

**Što je pokrenuto na stvarnom modelu** navedeno je u odjeljku [Dokle smo stigli](../README.md#dokle-smo-stigli).
