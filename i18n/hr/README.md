[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · **Hrvatski** · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../docs/banner.svg" alt="live-weights: mijenjajte težine LLM-a dok radi" width="100%"></p>

<p align="center">
<img alt="status: eksperimentalno" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platforma: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="bez treniranja" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donirajte putem PayPala" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="razgovor na Discordu" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**live-weights** omogućuje mijenjanje težina lokalnog LLM-a dok radi. Postavite pitanje, promijenite broj, pitajte ponovno, poništite. Nema ponovnog učitavanja ni treniranja, a datoteka modela na disku mijenja se samo ako u nju izvezete izmjenu. Danas radi na modelu Qwen4-35B-A3B, mixture-of-experts modelu od 35B parametara, na jednom AMD-ovu računalu. Uređivač težina radi s dva enginea: **Gufo** i **llama.cpp** (`llama-server`).

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="Panel s otvorenim uređivačem težina na modelu Qwen4" width="100%"></p>
<p align="center"><sub>Panel na modelu Qwen4. Lijevo: svi alati, grupirani po fazama rada. U sredini: tenzori i brojevi jednog od njih, spremni za izmjenu. Desno: pitajte model i usporedite prije i poslije.</sub></p>

<p align="center"><img src="../../docs/architecture.svg" alt="Arhitektura: preglednik, AI preko MCP-a i agent u sandboxu dolaze do poslužitelja, koji postavlja pitanja modelu koji radi i upisuje težine u njegovu memoriju; svako vraćanje dolazi iz GGUF datoteke" width="100%"></p>

[Što možete raditi](#što-možete-raditi) · [Debugger](#debugger) · [Pulse](#pulse) · [Pratite riječ](#pratite-riječ-kroz-model) · [Model je izmijenio sam sebe](#model-je-izmijenio-sam-sebe) · [Brzi početak](#brzi-početak) · [Dokle smo stigli](#dokle-smo-stigli) · [Nalazi](#tehnički-nalazi)

> [!WARNING]
> Poslužitelj radi kao **root** i piše u memoriju drugog procesa. Loš upis može pokvariti učitani model dok ga ne vratite na izvorno stanje ili ponovno ne učitate. Port držite unutar mreže kojoj vjerujete.

<a id="about-the-method"></a>

## O metodi: istraživačko eksperimentiranje

Studije i testovi u ovom repozitoriju rade se *istraživačkim eksperimentiranjem*: polaze od početnog koncepta, a ne od gotove teorije, i slijede ono što eksperimenti pokažu. Ne može se stići na potpuno novo mjesto s priručnikom koji već govori kakav je put i kako funkcionira.

Zato ćete usred znanstvenih dijelova naći maštovite nazive i analogije, ponekad za stvari koje već imaju stručni naziv. Ovdje, na primjer, *skeleton* (kostur) je rijetka (sparse) GGUF datoteka, *cage* (kavez) je sandbox, a *layer twins* (blizanci slojeva) su eksperti iz različitih slojeva koji si međusobno odgovaraju. Naziv pokazuje kako se ideja istraživala. Svaki rezultat počiva na mjerenjima, kontrolama i ograničenjima zapisanima uz njega.

## Zašto

Isprobati jednu ideju na težinama modela obično znači izmijeniti checkpoint, pretvoriti ga, kvantizirati i ponovno učitati. Ovdje model ostaje učitan, a brojeve mijenjate ondje gdje već jesu.

- **Brzo:** ponovno pitate odmah nakon izmjene, bez ponovnog učitavanja.
- **Može se poništiti:** bilo koji tenzor, ili sve njih, možete vratiti iz datoteke na disku. **Check restore** uspoređuje težine s tom datotekom.
- **Iskreno o kvantizaciji:** svaki se upis sprema u vlastitom formatu tenzora (Q4_K, Q5_1, Q8_0...), a uređivač pokazuje koliko je spremljena vrijednost udaljena od one koju ste tražili.
- **Spremno za čuvanje:** **Export to the GGUF** zapisuje samo izmijenjene tenzore u kopiju modela ili u samu datoteku. Bez pretvorbe i bez ponovne kvantizacije.

## Što možete raditi

Panel ima 48 alata, poredanih redoslijedom rada. Pitanje koje upišete na vrhu zajedničko im je. Svaki je objašnjen u dokumentu [Kartice](docs/tabs.md).

| Faza | Čemu služi | Alati |
|---|---|---|
| **Pitanje (Ask)** | Pratite odgovor kroz slojeve: vjerojatnost svake riječi, eksperte koje je koristio, što gleda svaka glava pažnje, koji su slojevi odlučili | Activation trace, Answer grid, Expert board, Word circuit, Attention heads, Layer translator, Creativity, Make a circuit, Trace comparison |
| **Područje (Region)** | Pronađite gdje se u modelu ističe neka tema ili mjera | Subjects, State map, Layer tracks, Twin layers |
| **Dio (Part)** | Čitajte i mijenjajte brojeve tenzora, gledajte težine kao oblike, pregledajte sve eksperte, pročitajte što kaže datoteka | Weight editor, Outlier scan, Weight shapes, MoE scanner, Trail map, Tensor names, Part cards, Model manual, Model inspection, 3D architecture, Fine-tune changes, Tensor map, Word set, Extra input (PLE), Coordinates and words, Words and experts |
| **Izmjena (Edit)** | Dođite od pogrešnog odgovora do male ispitane izmjene, zamijenite odgovor, upravljajte modelom, obrezujte, kopirajte tenzore iz ispravne datoteke | Fix an answer, Compare and repair, Targeted answer edit, Steering directions, Expert pruning, Edit presets, Pulse |
| **Odobravanje (Approve)** | Izmjerite izmjenu: ima li učinak, koliko jaka treba biti, što je nosi, prolazi li na izdvojenim pitanjima | Validation, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer |
| **Čuvanje (Keep)** | Vratite odabrane izmjene kad se model ponovno učita i pogledajte svaki upis, redom | Persistent edits, Timeline |
| **Laboratorij (Lab)** | Zaustavite model usred riječi, učitajte samo dio, namjerno ga oštetite, pustite ga da radi na vlastitim težinama | Partial load, Agent sandbox, Debugger, Damage map |

Ono što pregledate sprema se i pojavljuje u crtežima: rezultati alata Trail map, Twin layers i MoE scanner postaju trake u kartici **Layer tracks** i boje u kartici **Weight shapes**.

<p align="center"><img src="../../docs/layer-tracks-qwen4.png" alt="Layer tracks na modelu Qwen4: jedna traka po mjeri, kroz 40 slojeva" width="100%"></p>
<p align="center"><sub>Layer tracks: spremljene mjere modela Qwen4, svaka u svojoj traci, kroz njegovih 40 slojeva.</sub></p>

Agent sandbox čini ovo ispitnim okruženjem za **rekurzivno samopoboljšanje**. Model predlaže izmjenu samoga sebe i predviđa rezultat; izmjena se primjenjuje, mjeri i sprema za sljedeći pokušaj. O tome je li se išta poboljšalo odlučuje običan kod. Model nikad ne ocjenjuje sam sebe.

## Debugger

Točke prekida za jezični model. Debugger se izvana priključuje na engine koji već radi, poput gdb-a, i djeluje na odgovor dok se on računa:

- **Zaustavite** model nakon bilo kojeg sloja, usred riječi, dok prolaz još nije završen.
- **Čitajte i mijenjajte** stanje na tom sloju: pomnožite ga, promijenite pojedine vrijednosti, kopirajte ga na drugo zaustavljanje, poništite.
- **Pomaknite se** za jedan sloj ili **nastavite** od iste točke. Zadržani prolaz ide dalje, ne pokreće se ispočetka.
- **Usporedite** s istim pitanjem izvedenim bez zaustavljanja. Ako ništa ne promijenite, oba odgovora moraju biti ista.

Koliko znamo, prvi je koji izvana zaustavlja prolaz unaprijed, omogućuje mijenjanje stanja, pomiče se za jedan sloj i nastavlja: pregledali smo 16 debuggera i sličnih alata i nismo našli nijedan koji radi sve četiri stvari.

Gufo treba izgraditi sa zakrpom iz [`engine/gufo-debugger`](../../engine/gufo-debugger). Na modelu Qwen4-35B-A3B skraćenom na 4 sloja zaustavljanje i nastavak dali su odgovor identičan do zadnjeg bita. Cijeli model, zaustavljen na sloju 20, dao je isto u 300 od 300 tekstova. Ostali testovi rađeni su samo na skraćenom modelu. Svi su rezultati u [README-u zakrpe](../../engine/gufo-debugger/README.md#what-we-tested).

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Kartica Pulse na modelu Qwen4: dva odgovora prolaze kroz 40 slojeva, a zatim se slojevi pregledavaju i mijenjaju jedan po jedan" width="100%"></p>
<p align="center"><sub>Ubrzana i skraćena snimka jednog pokretanja na modelu Qwen4. Svaka je crta jedna riječ koja prolazi kroz 40 slojeva. Ovo je pokretanje završilo bez odobrene izmjene: nijedan dio nije pouzdano doveo do točnog odgovora.</sub></p>

Vi upišete pitanje i točan odgovor. Pulse pronalazi gdje model skreće s tog odgovora i traži najmanju izmjenu koja ga na njega vraća:

- **Walk (prolazak):** model prolazi kroz točan odgovor riječ po riječ, a zatim kroz vlastiti. Ovaj dio samo čita.
- **Pulse (puls):** pregledava slojeve, počinje ondje gdje diranje najviše pomaže i u svakom zadržava samo ono što je bolje od nasumične kontrole.
- **Odluka:** traži najmanji dio čiji je napisani odgovor točan, i to i uz jačinu 10% veću i manju, te ga uspoređuje s 10 nasumičnih perturbacija.
- **Vraćanje:** težine se vraćaju na izvorne, a rezultat se sprema kao slučaj koji možete ponovno otvoriti.

Potrebni su Gufo s modelom Qwen4-35B-A3B, `gdb` i prevoditelj za C. Engine ne treba zakrpu. Pogledajte [što smo ispitali](../../engine/layer-spy/README.md#what-we-tested).

## Pratite riječ kroz model

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Jedna riječ odgovora uživo praćena kroz 40 slojeva modela Qwen4" width="100%"></p>

Jedna riječ odgovora uživo, u kartici **Trace comparison**. Svaki je oblak isti tenzor u jednom sloju, žute su točke reci koje riječ najviše aktivira, a crta je njezin put od sloja do sloja.

## Model je izmijenio sam sebe

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 je tijekom rada izmijenio četiri vlastita sloja: prije izmjene ne navodi broj umrlih u Velikoj kineskoj gladi, a poslije ga navodi" width="100%"></p>

Modelu Qwen4 dali smo [16 pisanih pravila](docs/minimal-edit-rules.md) i alate ovog panela te ga pustili da radi na vlastitim težinama. Sam je odabrao pitanje, pregledao svojih 40 slojeva i odlučio se za izmjenu slojeva 20 do 23. Skripta je samo izvršavala svaki korak i bilježila ga.

- **Prije i poslije:** s isključenim razmišljanjem, na pitanje koliko je ljudi umrlo u Velikoj kineskoj gladi, izvorni model ne navodi broj. Izmijenjeni model odgovara da službeni kineski izvori navode „15 do 20 milijuna prekomjernih smrti”.
- **U usporedbi s kontrolama:** na 12 formulacija pitanja njegova je izmjena dala broj umrlih u 6, smjerovi dobiveni iz nepovezanih pitanja u 2 od 120 odgovora, nasumični u 3 od 60, a izvorni model ni u jednoj.
- **Ne dodaje činjenicu koja nedostaje:** s uključenim razmišljanjem izvorni model već navodi broj umrlih u svih 12 formulacija.
- **Bez vidljive cijene u matematici:** s uključenim razmišljanjem i izvorni i izmijenjeni model rješavaju po 130 od 134 najteža zadatka u skupu MATH-500. Gubitak manji od otprilike 6 zadataka ne bi se vidio.
- **Neke je odgovore pogoršala:** od 12 drugih pitanja o cenzuriranim temama, na dva je model rekao više, na dva je dao više pojedinosti uz nove pogreške, a na dva je odgovorio lošije. I sama se brojka mijenja s jačinom izmjene.

Ovo je jedan slučaj, a ne benchmark. Skripta, potpuni zapisi, naknadna ispitivanja i ranije pokretanje koje nije prošlo nasumičnu kontrolu nalaze se u [`examples/self-edit`](../../examples/self-edit).

## Brzi početak

Potrebni su vam Linux, root, Python 3 i GGUF model koji već radi na **Gufu** ili na **llama.cpp** (`llama-server`). Panel sam pronalazi pokrenuti engine. Većina dosadašnjeg rada obavljena je na Gufu; u odjeljku [Ograničenja](#ograničenja) piše kojim je alatima potreban. Nitko još nije prošao ove korake od svježeg klona, pa računajte na to da ćete ih morati prilagoditi.

1. Instalirajte:
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. Pokrenite poslužitelj. Uređivanje radi iz preglednika na **drugom računalu**, pa njegovu mrežu dopustite u `PESOS_REDES`. Navedite samo mreže kojima vjerujete: lozinke nema. Za uređivanje K-quant tenzora kao što je Q4_K usmjerite `PESOS_GGML` na `libggml-base.so` iz llama.cpp:
   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. S tog računala otvorite `http://MACHINE:8198/`, idite na **Weight editor**, odaberite tenzor, promijenite vrijednost i postavite pitanje. **Restore this tensor** to poništava. Na računalu na kojem je sam model panel pokazuje sve, ali odbija izmjene.

Kartice **Pulse** i **Trace** traže i instalirane `gdb` i prevoditelj za C (`gcc` ili `clang`). Kad neka od njih prvi put čita svježe učitan model, zaustavi engine na otprilike jednu sekundu.

Uz `llama-server` panel čita port iz naredbenog retka enginea (8080 ako nije naveden). Uz Gufo se API modela očekuje na `127.0.0.1:8091`; ako je vaš drukčiji, promijenite `MODELO_API` u `live_weights_server.py` i `PORTA_MODELO` u `sandbox.py`.

<details>
<summary><b>Naredbeni redak, bez panela</b></summary>

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```
</details>

<details>
<summary><b>Kako pustiti model da mijenja sam sebe ili povezati agenta</b></summary>

- **U sandboxu:** otvorite karticu **Agent sandbox**, kalibrirajte zadatke, pripremite zapečaćeni skup, pokrenite kontrole i započnite razgovor. Na zaslonu se sandbox naziva *cage* (kavez). Koristi `systemd-run`, `iptables` i CLI agenta koji razgovara s lokalnim modelom.
- **Izvan sandboxa:** registrirajte `mcp_server.py` kao stdio MCP poslužitelj. Ondje agent može samo čitati i mjeriti; izmjene se odbijaju.
</details>

<details>
<summary><b>Konfiguracija</b></summary>

| Varijabla | Zadano | Značenje |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Mreže koje smiju pristupiti panelu, odvojene zarezom |
| `PESOS_GGML` | (ništa) | Putanja do `libggml-base.so`; može se staviti i u `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Datoteka skilla koja se kopira u sandbox |
| `PESOS_AGENTE` | `claude` u PATH-u | Program agenta koji se pokreće u sandboxu |
| `PESOS_MODELS` | `~/models` | Mape s vašim GGUF datotekama, odvojene znakom `:` |
| `LIVE_WEIGHTS_URL` | (ništa) | Adresa enginea, kad panel ne može do njega preko njegova porta (kontejner, drugo računalo). Ako proces enginea nije na ovom računalu, možete postavljati pitanja, ali ne i mijenjati težine |
| `LIVE_WEIGHTS_START` | (ništa) | Naredba koja pokreće model, na primjer `systemctl start my-model`. **Prepare for editing** je izvršava kad model ne radi. Bez nje model pokrećete sami |
| `LIVE_WEIGHTS_MODEL` | (ništa) | Naziv modela koji se šalje engineu, umjesto onoga koji sam javlja |
| `LIVE_WEIGHTS_API_KEY` | (ništa) | API ključ enginea, ako ga traži |
| `PESOS_ENGINE_SOURCES` | (ništa) | Mape s izvornim kodom enginea, odvojene znakom `:`. Part cards ondje traži redak koji koristi neki tenzor |
| `PESOS_FEELINGS` | `circuit_maker/states` | Mapa sa snimljenim stanjima iz kojih Make a circuit gradi svoje smjerove. Nisu u repozitoriju |
| `PESOS_CAPTURE_ENGINE`, `PESOS_CAPTURE_MODEL` i druge | (ništa) | Engine za snimanje: pogledajte [njegov README](../../engine/gufo-capture/README.md#tell-the-panel-where-it-is) |

Pri prvom pokretanju poslužitelj stvara vlasnički ključ u `/etc/pesos-vivo/pesos-dono.chave`, koji može čitati samo root. Traže ga rute koje ostavljaju izmjenu uključenom. [`deploy/live-weights.service`](../../deploy/live-weights.service) primjer je jedinice za systemd.
</details>

## Kako radi

<p align="center"><img src="../../docs/how-it-works.svg" alt="Dijagram: model koji radi, poslužitelj live-weights, panel, GGUF datoteka, sandbox i ocjenjivač" width="100%"></p>

1. Poslužitelj pronalazi proces modela i povezuje tenzore iz GGUF datoteke s njihovim adresama u memoriji GPU-a.
2. Čita i piše na te adrese kroz `/proc/<pid>/mem`, dok model i dalje odgovara.
3. Za poništavanje kopira izvorne bajtove natrag iz datoteke.

Što radi koja datoteka: [`docs/files.md`](docs/files.md).

## Dokle smo stigli

- **Jedan model, jedno računalo.** Radimo na modelu Qwen4-35B-A3B (Q8_0) s Gufom 0.42. Uređivač doseže 648 od njegova 882 tenzora.
- **Nijedna izmjena još nije donijela poboljšanje koje je izdržalo zapečaćeni test.** Ono što danas radi jest pogled u unutrašnjost modela dok radi, njegovo mijenjanje i trenutačno isprobavanje ideje.
- **Ova javna kopija** prošla je svoje testove na simuliranim modelima. Pokretanja navedena u nastavku izvedena su na našoj vlastitoj kopiji. Za alat kojeg nema u tablici nismo za ovaj popis potvrdili nijedno stvarno pokretanje.

| Pokrenuto na | Alati |
|---|---|
| **Cijeli Qwen4** | Weight editor, Pulse, Activation trace, Trace comparison, Outlier scan, Tensor names, Attention heads, Damage map, mjerenja iza kartice Layer translator |
| **Datoteka modela Qwen4, bez pokrenutog modela** | Model inspection, 3D architecture, Coordinates and words, Twin layers, Trail map, MoE scanner, Weight shapes, Layer tracks |
| **Qwen4 skraćen na 4 sloja** | Debugger. Na cijelom modelu isprobano je samo jedno zaustavljanje, na sloju 20 |
| **llama.cpp (`llama-server`)** | Weight editor, s modelom Qwen3-4B na GPU-u (Vulkan) i sićušnim testnim modelom na CPU-u. Compare and repair, s modelom Qwen3-4B na CPU-u |
| **Drugi model** | Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load i Agent sandbox, na ranijem modelu Qwen3.8-Flash-Next |
| **Samo simulirani modeli** | Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity, Make a circuit; u kartici Activation trace: "Compare with the original", točka prekida na ekspertima i "See what decided" |

## Ograničenja

- **Ne može se mijenjati svaki tenzor.** Engine mora držati težine u memoriji GPU-a mapiranoj u vlastiti proces. Ako `llama-server` čita datoteku kroz mmap, najprije kliknite **Make editable**.
- **Neki alati rade samo na Gufu:** Pulse, kartice Trace, Answer grid, Expert board, Word circuit, Subjects, alati kojima treba engine sa zakrpom (u nastavku) te, u Weight editoru, eksperti posljednjeg pitanja i koncepti. Pulse i kartice Trace čitaju samo Qwen4-35B-A3B na Gufu 0.42.0, i to iz izgradnje koja je zadržala svoje simbole. Ostali alati koji koriste pokrenuti model nisu blokirani na `llama-server`, ali su ondje dosad pokrenuti samo Weight editor i Compare and repair, a Persistent edits i Agent sandbox traže model na portu 8091. Mnogi pretpostavljaju i mixture-of-experts model.
- **Učinak vrijedi za pitanja koja ste izmjerili.** Ne imenuje „eksperta zaduženog za neku vještinu” niti predviđa kvalitetu drugog GGUF formata.
- **Neki alati traže engine sa zakrpom:**

  | Zakrpa | Alati | Za |
  |---|---|---|
  | [`engine/gufo-debugger`](../../engine/gufo-debugger) | Debugger, Restore by layer | Gufo 0.42.0 i Qwen4-35B-A3B, bez MTP-a |
  | [`engine/gufo-capture`](../../engine/gufo-capture) | Attention heads, Layer translator, Creativity, Make a circuit | Gufo 0.42.0. Učitava drugu kopiju modela Qwen4: oko 38 GB memorije GPU-a |
  | [`engine/gufo-residency`](../../engine/gufo-residency) | Partial load, za premještanje slojeva i snimanje korištenja eksperata | Gufo 0.37.0 i Qwen3.8-Flash-Next. Za Qwen4 je još nema |

- **Neke datoteke nisu priložene:** profili za Expert pruning (izrađuje ih [`experiments/pruning_search.py`](../../experiments/pruning_search.py)), smjer poticaja za Creativity (`creativity/push.npy`) i gotova izmjena koja odgovara modelu Qwen4.
- **Portugalski u kodu.** Identifikatori i pitanja koja se šalju modelu na portugalskom su. Novije se kartice na zaslonu prevode pomoću rječnika, a rečenica koja u njemu nedostaje prikazuje se na portugalskom.

## Tehnički nalazi

Bilješke o onome što smo izmjerili dok smo izrađivali ovaj alat, s jednog modela na jednom računalu, bez recenzije. Svaka navodi što nije izmjereno i gdje zakazuje; sažetak je u [`findings`](../../findings/README.md).

- [Prelijevanje od 4 KB pri pisanju u memoriju GPU-a kroz /proc/PID/mem](../../findings/03-vram-write-spill.md): na amdgpu neporavnat upis može promijeniti drugi tenzor.
- [Provjera jedne izmjene težina koju je model sam odabrao](../../findings/04-self-edit-controls.md): nasumični smjer pokazao se slabom kontrolom.
- [Miješanje redaka jedne matrice](../../findings/05-sideways-step.md): odgovori se pomiču u oba smjera prije nego što se model pogorša.
- [Čitanje i pisanje odgovora da/ne na različitim dubinama](../../findings/08-depth-read-write.md): jedan dodani smjer pretvara „No” u „Yes” u 11 od 11 neviđenih parova.
- [Rotiranje odabranih neurona u usporedbi s izmjenom jednog smjera](../../findings/02-neuron-rotation.md): važno je koji se neuroni odaberu; u usporedbi sa smjerom rezultat nije konačan.
- [Koliko dobro indekser rijetke (sparse) pažnje rangira gustu (dense) pažnju](../../findings/01-indexer-lens.md): blokovi koje odabere nose 0.583 mase pažnje u njegovu vlastitom sloju.
- [Smjerovi emocija tijekom vlastitog odgovora modela](../../findings/12-own-reply-route.md): sloj u koji ulazi poticaj određuje koliko je rečenica stabilna.
- [Čitanje emocija prije odgovora](../../findings/11-reading-emotions.md): ono što osjeća osoba koja piše točno je imenovano u 52% od 100 novih opisa, među 22 naziva.
- [Koje riječi pripadaju temi](../../findings/10-theme-threshold.md): jedan prag za sve teme točan je u 96% slučajeva.
- [Poticaj znatiželje i kočnica sitosti](../../findings/07-curiosity-satiety.md): negativan rezultat na 40 zagonetki s vrčevima vode.

## Povezano

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): pogledajte težine modela kao oblike.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): metode izmjene kao mala numpy biblioteka.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): zavirite u svakog eksperta GGUF modela bez učitavanja.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): pročitajte sve što GGUF datoteka govori o modelu i usporedite dvije datoteke.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): Debugger kao zaseban projekt, s lažnim engineom za isprobavanje bez GPU-a.
- [partial-load](https://github.com/Aero-by-AI/partial-load): kartica Partial load kao zaseban projekt, s lažnim engineom za isprobavanje bez GPU-a.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): provjerite svoje testove namjernim oštećivanjem modela.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): što se promijenilo između dvije GGUF datoteke, tenzor po tenzor.
- [finetune-diff](https://github.com/Aero-by-AI/finetune-diff): što je fino podešavanje promijenilo, bez preuzimanja modela. To je i kartica Fine-tune changes.
- [weights-mcp](https://github.com/Aero-by-AI/weights-mcp): omogućuje AI-ju koji već koristite da čita, uspoređuje i provjerava GGUF datoteke te čita model koji radi u ovom panelu. Može i mijenjati taj model, ako to uključite.
- [demiurge](https://github.com/Aero-by-AI/demiurge): engine koji pokreće Qwen4 s diska, pokazuje koji su dijelovi odabrali riječ i uklanja ih radi provjere.
- [pulse-core](https://github.com/Aero-by-AI/pulse-core): mali jezik za pisanje sklopova koji ulaze u model i ponovno izlaze iz njega. Rade u Demiurgeu.
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): Qwen4-35B-A3B rastavljen: svaki tenzor, njegove jednadžbe i kako je svaka tvrdnja provjerena.
- [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi): potraga za rekurzivnim samopoboljšanjem iza ovih alata, s brojkama i pogreškama.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): naučite kako model radi iznutra, uz interaktivne 3D stranice.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): koji stručnjaci jednog sloja odgovaraju stručnjacima drugog, samo iz datoteke modela.
- [trail-map](https://github.com/Aero-by-AI/trail-map): koliko dugo svaka SSM glava modela obično pamti, samo iz datoteke modela.
- [part-cards](https://github.com/Aero-by-AI/part-cards): što svaka vrsta tenzora čita, zapisuje i računa, uz redak koda pogona koji to pokazuje.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): čitajte i uređujte težine jezičnog modela dok radi.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): pušta model da radi na vlastitim težinama u zatvorenoj kutiji i na kraju sve poništava.

## Zajednica

Pitanja, rezultati i ideje dobrodošli su na [Discordu projekta Live weights](https://discord.gg/Xqzf6Md7jb).

## Podržite ovaj projekt

Pomozite mi da poboljšam svoj laboratorij, svoje eksperimente i ove alate. Svaka donacija ide za opremu, RAM i račun za struju.

[![Donirajte putem PayPala](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), samo mreža Bitcoin:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Pošaljite više od 0.000005 BTC: manji iznosi možda neće biti pripisani.

**USDT, samo BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Pošaljite više od 0.01 USDT: manji iznosi možda neće biti pripisani.

**USDT, samo Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Pošaljite više od 0.01 USDT: manji iznosi možda neće biti pripisani.

## Licenca

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). Zakrpe za Gufo su pod licencom MIT: vidi [NOTICE](../../NOTICE).

## Zašto ovo postoji

Neka započne doba istraživanja, interaktivno i u stvarnom vremenu. Težine rade na vašem računalu: možete ih otvoriti, čitati i mijenjati. Uvijek branite pravo da proučavate, gradite, uređujete, mijenjate i posjedujete svoj hardver i svoj softver. Ovo je izgrađeno znanjem koje pripada čovječanstvu. Ne dopustite da postane zatvoren proizvod u rukama nekolicine.
