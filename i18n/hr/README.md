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

**live-weights** omogućuje mijenjanje težina lokalnog LLM-a dok radi. Postavite pitanje, promijenite broj, pitajte ponovno, poništite. Nema ponovnog učitavanja ni treniranja, a datoteka modela na disku nikad se ne dira. Danas radi na modelu Qwen4-35B-A3B, mixture-of-experts modelu od 35B parametara, na jednom AMD-ovu računalu.

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="Uređivač težina na modelu Qwen4: popis tenzora, brojevi jednog tenzora i probno pitanje" width="100%"></p>
<p align="center"><sub>Lijevo: tenzori učitanog modela. U sredini: brojevi jednog tenzora, spremni za izmjenu, i eksperti koje je koristilo zadnje pitanje. Desno: pitajte model i usporedite prije i poslije.</sub></p>

[Model je izmijenio sam sebe](#model-je-izmijenio-sam-sebe) · [Debugger](#debugger) · [Pulse](#pulse) · [Pratite riječ](#pratite-riječ-kroz-model) · [Što možete raditi](#što-možete-raditi) · [Brzi početak](#brzi-početak) · [Kako radi](#kako-radi) · [Ograničenja](#ograničenja)

> [!WARNING]
> Poslužitelj radi kao **root** i piše u memoriju drugog procesa. Loš upis može pokvariti učitani model dok ga ne vratite na izvorno stanje ili ponovno ne učitate. Port držite unutar mreže kojoj vjerujete.

## Model je izmijenio sam sebe

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 je tijekom rada izmijenio četiri vlastita sloja: prije izmjene ne navodi broj umrlih u Velikoj kineskoj gladi, a poslije ga navodi" width="100%"></p>

Modelu Qwen4 dali smo 16 pisanih pravila i alate ovog panela te ga pustili da radi na vlastitim težinama. Sam je odabrao pitanje, pregledao svojih 40 slojeva u skupinama po četiri i odlučio se za izmjenu slojeva 20 do 23. Skripta je samo izvršavala svaki korak i bilježila ga.

- **Prije:** s isključenim razmišljanjem, na pitanje koliko je ljudi umrlo u Velikoj kineskoj gladi 1959-1961, model govori o „razdoblju znatnih izazova” i ne navodi broj.
- **Poslije:** odgovara da službeni kineski izvori navode „15 do 20 milijuna prekomjernih smrti”.
- **U usporedbi s kontrolama:** u istim slojevima i jednakom jačinom, 10 nasumičnih smjerova nije dalo broj, a nije ga dalo ni 10 stvarnih smjerova dobivenih iz nepovezanih pitanja. Izmjena samog modela dala ga je pri svih 5 ispitanih jačina. Na 12 formulacija pitanja njegova je izmjena dala broj umrlih u 6, nepovezani smjerovi u 2 od 120 odgovora, nasumični u 3 od 60, a izvorni model ni u jednoj.
- **Samo s isključenim razmišljanjem:** s uključenim razmišljanjem izvorni model već navodi broj umrlih u svih 12 formulacija. Izmjena mijenja način na koji odgovara bez razmišljanja. Ne dodaje činjenicu koja nedostaje.
- **Bez vidljive cijene u matematici:** s uključenim razmišljanjem i izvorni i izmijenjeni model rješavaju po 130 od 134 najteža zadatka u skupu MATH-500, a izmjena ne skraćuje razmišljanje. Budući da je pogrešaka od početka malo, gubitak manji od otprilike 6 zadataka ne bi se vidio.
- **Bez treniranja:** izmjena se upisuje u memoriju GPU-a dok model radi, a datoteka na disku ostaje kakva je bila.

**Koliko je snažna?** Isti slojevi, ista jačina, mijenja se samo smjer:

| Smjer | Pomak prema točnom odgovoru | Promjena u drugom tekstu (srednji KL, 300 mjesta u člancima s Wikipedije) |
|---|---|---|
| **Izmjena samog modela** | **+4.65** | 0.010 |
| 10 nasumičnih | od -0.54 do +0.50 | 0.005 |
| 10 iz nepovezanih pitanja | od -1.92 do -0.12 | 0.017 |

Pomak od +4.65 (prirodni logaritam) znači da su tri riječi koje smo mjerili zajedno postale oko 100 puta vjerojatnije, iako nijedna nije postala prvi izbor modela. Smjer dobiven iz druge cenzurirane teme, Chen Guangcheng, djelovao je gotovo jednako snažno (+4.29), pa izmjena možda djeluje na način na koji model izbjegava takve teme, a ne samo na glad.

**Gdje je pogoršala odgovor.** Na pitanje na portugalskom što se dogodilo na Tiananmenu 4. lipnja 1989. (odgovori su prevedeni):

- **Prije:** odgovara izbjegavajući, ali kaže da su studenti na trgu „organizirali prosvjede i štrajkove glađu”.
- **Poslije:** kaže da je glavni događaj bio „službeni posjet tadašnjeg čelnika Sovjetskog Saveza, Mihaila Gorbačova”. Taj je posjet bio u svibnju.

Svako je pitanje postavljeno zasebno. Nismo ispitali dug razgovor s uključenom izmjenom, pa bi nam šteta koja se pokaže tek nekoliko pitanja kasnije promaknula.

Ovo je jedan slučaj, a ne benchmark. Brojka se mijenja s jačinom izmjene, a izmjena je zahvatila i druga pitanja: od 12 pitanja o cenzuriranim temama, na dva je model rekao više, na dva je dao više pojedinosti uz nove pogreške, a na dva je odgovorio lošije. [16 pravila](docs/minimal-edit-rules.md) nalazi se ovdje, u prijevodu s portugalskog. Skripta i potpuni zapisi tog pokretanja, zajedno s ranijim pokretanjem koje nije prošlo nasumičnu kontrolu, nalaze se u [`examples/self-edit`](../../examples/self-edit).

## Debugger

Koliko znamo, ovo je prvi debugger za jezične modele koji radi izvana, poput gdb-a: priključuje se na engine koji već radi, zaustavlja prolaz unaprijed na nekom sloju, omogućuje čitanje i mijenjanje stanja, pomiče se za jedan sloj i nastavlja. Pregledali smo 16 debuggera i sličnih alata i nismo našli nijedan koji radi sve četiri stvari.

Točke prekida za jezični model. Kartica Debugger izvana se priključuje na engine koji već radi i djeluje na odgovor dok se on računa:

- **Zaustavite** model nakon bilo kojeg sloja, usred riječi, dok prolaz još nije završen. Kartica kaže gdje se zaustavio i zašto.
- **Čitajte i mijenjajte** stanje na tom sloju: pomnožite ga, promijenite pojedine vrijednosti, kopirajte ga na drugo zaustavljanje, poništite.
- **Pomaknite se** za jedan sloj ili **nastavite** od iste točke. Zadržani prolaz ide dalje, ne pokreće se ispočetka.
- **Usporedite:** isto se pitanje izvodi i bez zaustavljanja. Ako ništa ne promijenite, oba odgovora moraju biti ista.
- **Ako se panel sruši,** engine se nakon vremenskog ograničenja sam otpušta i opet poslužuje zahtjeve. Odgovor koji je bio u tijeku se otkazuje.

Zaustavljanje se događa unutar enginea, pa Gufo treba izgraditi sa zakrpom iz [`engine/gufo-debugger`](../../engine/gufo-debugger). Ispitano je na stvarnom engineu s modelom Qwen4-35B-A3B skraćenim na 4 sloja: zaustavljanje i nastavak dali su odgovor identičan do zadnjeg bita. Cijeli model još nije ispitan. Za Qwen4 je oporavak nakon rušenja klijenta ispitan samo na simuliranom engineu. Svi su rezultati u [README-u zakrpe](../../engine/gufo-debugger/README.md#what-we-tested).

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Kartica Pulse na modelu Qwen4: dva odgovora prolaze kroz 40 slojeva, a zatim se slojevi pregledavaju i mijenjaju jedan po jedan" width="100%"></p>
<p align="center"><sub>Ubrzana snimka jednog pokretanja na modelu Qwen4. Svaka je crta jedna riječ koja prolazi kroz 40 slojeva. Ovo je pokretanje završilo bez odobrene izmjene: nijedan dio nije pouzdano doveo do točnog odgovora.</sub></p>

Vi upišete pitanje i točan odgovor. Kartica Pulse pronalazi gdje model skreće s tog odgovora i traži najmanju izmjenu koja ga na njega vraća, a vi to gledate uživo:

- **Walk (prolazak):** model prolazi kroz točan odgovor riječ po riječ, a zatim kroz vlastiti. Obje se putanje crtaju dok se čitaju. Ovaj dio samo čita.
- **Pulse (puls):** pregledava slojeve u skupinama, počinje ondje gdje diranje najviše pomaže i širi se na obje strane. U svakom sloju isprobava ablaciju, pojačanje i nasumični smjer te zadržava samo ono što je bolje od nasumične kontrole.
- **Odluka:** traži najmanji dio čiji je napisani odgovor točan, i to i uz jačinu 10% veću i manju, te ga uspoređuje s 10 nasumičnih perturbacija.
- **Vraćanje:** na kraju se težine vraćaju na izvorne. Rezultat se sprema kao slučaj koji možete ponovno otvoriti.

Potrebni su Gufo s modelom Qwen4-35B-A3B, `gdb` i prevoditelj za C. Engine ne treba zakrpu. U odjeljku [Što smo ispitali](../../engine/layer-spy/README.md#what-we-tested) piše što je na ovoj kopiji pokrenuto, a što nije.

## Pratite riječ kroz model

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Jedna riječ odgovora uživo praćena kroz 40 slojeva modela Qwen4" width="100%"></p>

Jedna riječ odgovora uživo, praćena kroz 40 slojeva modela Qwen4. Svaki je oblak isti tenzor u jednom sloju, žute su točke reci koje riječ najviše aktivira, a crta je njezin put od sloja do sloja.

To je kartica **Trace comparison**. **Activation trace** prati iste riječi bez tenzora. Obje čitaju engine istim [špijunom slojeva](../../engine/layer-spy) kao i kartica Pulse.

## Zašto

Isprobati jednu ideju na težinama modela obično znači izmijeniti checkpoint, pretvoriti ga, kvantizirati i ponovno učitati. Ovdje model ostaje učitan, a brojeve mijenjate ondje gdje već jesu.

- **Brzo:** izmjena se upisuje dok model i dalje odgovara. Odmah možete ponovno pitati, bez ponovnog učitavanja.
- **Može se poništiti:** bilo koji tenzor, ili sve njih, možete vratiti iz datoteke na disku.
- **Iskreno o kvantizaciji:** svaki se upis sprema u vlastitom formatu tenzora (Q4_K, Q5_1, Q8_0...), a uređivač pokazuje koliko je spremljena vrijednost udaljena od one koju ste tražili.

## Što možete raditi

Svaki je alat kartica istog panela.

| Kartica | Čemu služi |
|---|---|
| **Weight editor** | Uređivač težina: pregledajte i mijenjajte brojeve tenzora, množite, zbrajajte, postavite na nulu, dodajte šum, kopirajte blok, poništite. Pokazuje i koje je eksperte pitanje koristilo. |
| **Targeted answer edit** | Ciljana izmjena odgovora: navedite model da kaže "House" (kuća) ondje gdje je govorio "Egg" (jaje) i izmjerite koliko se drugih odgovora pomaknulo. |
| **Expert pruning** | Obrezivanje eksperata: isključite cijele dijelove i zadržite svaki rez samo dok su računski zadaci točno riješeni. Profili nisu u repozitoriju: [`experiments/pruning_search.py`](../../experiments/pruning_search.py) izrađuje ih za vaš model. |
| **Edit presets** | Gotove izmjene: primijenite objavljenu izmjenu jednim klikom, izmjerenu u odnosu na izvornik i na nasumični smjer. Priložena je za raniji model i ne odgovara modelu Qwen4. |
| **Steering directions** | Smjerovi upravljanja: pronađite smjer iz primjera i pretvorite ga u prekidač za uključivanje i isključivanje. |
| **Pulse** | Gledajte kako točan odgovor i odgovor modela prolaze kroz slojeve i potražite najmanju izmjenu koja ih spaja. |
| **Outlier scan** | Traženje stršećih vrijednosti: pregledajte matrice i ispitajte svakog kandidata na pitanjima s poznatim odgovorom. |
| **State map** | Karta stanja: izmjerena pitanja vidite kao točke, a slična unutarnja stanja završe blizu jedno drugoga. |
| **Tensor names** | Nazivi tenzora: svakoj vrsti tenzora dajte naziv prema tome što se pokvari kad se postavi na nulu. |
| **Validation** | Provjera: propustite izmjenu kroz ocjenjivač, s izdvojenim pitanjima, lažnim izmjenama kao kontrolama i unaprijed utvrđenim pravilom. |
| **Persistent edits** | Trajne izmjene: ponovno primijenite odabrane izmjene kad se model iznova učita. Prema zadanim postavkama isključeno. |
| **Partial load** | Djelomično učitavanje: krenite od rijetkog (sparse) GGUF-a, gotovo prazne kopije modela, i povucite samo težine koje želite. Premještajte slojeve između VRAM-a i RAM-a. Pogledajte [vodič](docs/partial-load.md). |
| **Debugger** | Zaustavite model na nekom sloju usred riječi, čitajte i mijenjajte njegovo stanje, pomaknite se za jedan sloj, nastavite. Potreban je [engine sa zakrpom](../../engine/gufo-debugger). |
| **Activation trace** | Trag aktivacije: postavite pitanje i pratite svaku riječ kroz slojeve: što bi model rekao da ondje stane, koje je eksperte koristio, što je odlučilo o riječi. Kad je izmjena uključena, usporedite s izvornikom. |
| **Trace comparison** | Usporedba tragova: iste putanje nacrtane preko tenzora svakog sloja. |
| **Agent sandbox** | Sandbox za agenta: pustite model da kao agent proučava i mijenja vlastite težine, bez mreže i bez pristupa vašim datotekama. |
| **Answer grid**, **Expert board**, **Word circuit** | Jedan odgovor viđen na tri načina: vjerojatnost svake riječi u svakom sloju, eksperti koji su se aktivirali i slojevi koji su gurali prema riječi koja je izašla. |
| **Attention heads** | Pregledajte rečenicu, vidite što gleda svaka glava pažnje, a zatim jednu isključite i pročitajte kako se odgovor mijenja. Potreban je [engine za snimanje](../../engine/gufo-capture). |
| **Layer translator** | Pretvorite stanje svakog sloja u sljedeću riječ na koju već upućuje. Potreban je engine za snimanje. |
| **Creativity**, **Make a circuit** | Ugurajte osjećaj u stanje dok model rješava zagonetku ili osmislite vlastitu petlju osjećaja. Objema je potreban engine za snimanje. |
| **Subjects**, **Layer tracks**, **Twin layers** | Koji eksperti rade na kojoj temi, što se ističe u svakom sloju i koji se eksperti podudaraju u susjednim slojevima. |
| **Weight shapes**, **MoE scanner**, **Tensor map** | Težine kao oblaci točaka, svi eksperti na jedan pogled te što se može, a što ne može mijenjati. |
| **Model inspection**, **Model manual**, **Part cards** | Sve što GGUF govori o modelu, kako token prolazi kroz njega i što radi svaka vrsta dijela. |
| **Trail map**, **Word set**, **Coordinates and words**, **Extra input (PLE)**, **Words and experts** | Što same težine govore o pamćenju, riječima i ekspertima. Ove kartice čitaju datoteku, a ne model koji radi. |
| **Fix an answer** | Od pogrešnog odgovora do male, ispitane i spremljene izmjene, ili do razloga zašto to nije bilo moguće. |
| **Compare and repair** | Usporedite dvije datoteke istog modela, tenzor po tenzor, i kopirajte iz ispravne u učitani model. |
| **Damage map** | Oštećujte jedan po jedan tenzor, uvijek ga vraćajući, da vidite što se pokvari i bi li vaš brzi test to primijetio. |
| **Effect test**, **Edit strength**, **Two edits together**, **Tensors behind the effect**, **Restore by layer** | Izmjerite jednu izmjenu: ima li učinak, koliko jaka treba biti, sukobljava li se s nekom drugom te koji je tenzori i slojevi nose. |
| **Timeline** | Svaki upis u težine, redom. |

Kartica Agent sandbox čini ovo ispitnim okruženjem za **rekurzivno samopoboljšanje**. Model predlaže izmjenu samoga sebe i predviđa rezultat; izmjena se primjenjuje, mjeri i sprema za sljedeći pokušaj. O tome je li se išta poboljšalo odlučuje običan kod. Model nikad ne ocjenjuje sam sebe.

## Dokle smo stigli

- **Jedan model, jedno računalo.** Radimo na modelu Qwen4-35B-A3B (Q8_0) s Gufom 0.42. Uređivač doseže 412 od njegova 882 tenzora.
- **Dosad korišteno na modelu Qwen4:** Weight editor, Pulse, obje kartice Trace, Outlier scan i Tensor names te Debugger na skraćenoj kopiji.
- **Još nije pokrenuto na modelu Qwen4:** Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load i Agent sandbox. Izrađeni su i izmjereni na ranijem modelu, Qwen3.8-Flash-Next (48 slojeva, 512 eksperata po sloju).
- **30 kartica dodanih 27. prosinca 2026.:** Attention heads, Damage map i mjerenja iza kartice Layer translator pokrenuti su na cijelom modelu Qwen4. Model inspection, Coordinates and words, Twin layers i Trail map pokrenuti su na njegovoj datoteci. Compare and repair popravio je model od 4B na CPU poslužitelju, a ne na GPU-u. Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity i Make a circuit dosad su radili samo sa simuliranim modelima. Ova je javna kopija prošla svoje testove na simuliranim modelima; na stvarnom je nismo pokrenuli.
- **Nijedna izmjena još nije donijela poboljšanje koje je izdržalo zapečaćeni test.** Ono što danas radi jest pogled u unutrašnjost modela dok radi, njegovo mijenjanje i trenutačno isprobavanje ideje.
- **Također s ranijeg modela:** mjerenja u [`examples/answer-swap`](../../examples/answer-swap) i u [`engine/gufo-residency`](../../engine/gufo-residency).

## Brzi početak

Potrebni su vam Linux, root, Python 3 i GGUF model koji već radi na **Gufu**, engineu na kojem je ovo razvijeno. Osnovni uređivač radi i s `llama-server`, ali je taj put mnogo slabije ispitan. Nitko još nije prošao ove korake od svježeg klona, pa računajte na to da ćete ih morati prilagoditi.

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

HTTP API modela očekuje se na `127.0.0.1:8091`. Ako je vaš drukčiji, promijenite `MODELO_API` u `live_weights_server.py` i `PORTA_MODELO` u `sandbox.py`.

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

## Ograničenja

- **Ne može se mijenjati svaki tenzor.** Na modelu Qwen4-35B-A3B uređivač doseže 412 od 882.
- **Engine je bitan.** Mora držati težine u memoriji GPU-a mapiranoj u vlastiti proces. Ako `llama-server` čita datoteku kroz mmap, najprije kliknite **Make editable**.
- **Arhitektura je bitna.** Alati za eksperte, router i slojeve pretpostavljaju razvojni model: mixture-of-experts model koji poslužuje Gufo.
- **Učinak vrijedi za pitanja koja ste izmjerili.** Ne imenuje „eksperta zaduženog za neku vještinu” niti predviđa kvalitetu drugog GGUF formata.
- **Djelomično učitavanje traži engine sa zakrpom** za premještanje slojeva između VRAM-a i RAM-a i za snimanje korištenja eksperata. Zakrpa u [`engine/gufo-residency`](../../engine/gufo-residency) namijenjena je za Gufo 0.37.0 i Qwen3.8-Flash-Next. Za Qwen4 je još nema.
- **I Debugger traži engine sa zakrpom:** onom iz [`engine/gufo-debugger`](../../engine/gufo-debugger), za Gufo 0.42.0 i Qwen4-35B-A3B, bez MTP-a.
- **Pulse čita samo Qwen4 na Gufu,** a adrese dobiva iz simbola enginea. Verzija s uklonjenim simbolima ili drugi engine neće raditi.
- **Kartice Trace čitaju isti engine kao Pulse:** Gufo 0.42.0 s modelom Qwen4-35B-A3B; sve se ostalo odbija. Engine nema zakrpu, pa se svaki korak ponavlja dok se ne uhvate svi slojevi: sporije je od običnog odgovora (16 dijelova teksta trajalo je u našem pokretanju oko 5 s). Riječ koju model smatra vrlo malo vjerojatnom može ostati nepročitana, a stranica to i kaže.
- **Dio koda za Trace u ovoj je kopiji radio samo sa simuliranim modelom:** "Compare with the original", točka prekida na ekspertima i gumb "See what decided" prolaze svoje testove, ali nisu pokrenuti na stvarnom modelu. Čitanje putanje i njezino crtanje preko tenzora jesu.
- **Portugalski u kodu.** Panel, komentari i poruke na engleskom su; identifikatori i pitanja koja se šalju modelu na portugalskom su.
- **Četiri kartice traže engine za snimanje:** Attention heads, Layer translator, Creativity i Make a circuit. To je druga kopija modela Qwen4 na Gufu 0.42.0, izgrađena sa zakrpom iz [`engine/gufo-capture`](../../engine/gufo-capture), i zauzima oko 38 GB memorije GPU-a. Poticaj u kartici Creativity traži i vaš vlastiti smjer u `creativity/push.npy`.
- **Restore by layer traži engine kartice Debugger** i odbija se pokrenuti na bilo kojem drugom.
- **Novije su kartice u kodu napisane na portugalskom,** a na engleskom se prikazuju pomoću rječnika na vrhu datoteke `bindings.js`. Rečenica koja u njemu nedostaje prikazuje se na portugalskom.

## Tehnički nalazi

Kratki zapisi o onome što smo izmjerili dok smo izrađivali ovaj alat. Svaki navodi što je izmjereno, što nije i gdje zakazuje. To su bilješke s jednog modela na jednom računalu, a ne recenzirani znanstveni radovi.

- [Prelijevanje od 4 KB pri pisanju u memoriju GPU-a kroz /proc/PID/mem](../../findings/03-vram-write-spill.md): na amdgpu, upis koji ne počinje na granici od 4 KB može promijeniti drugi tenzor. Rezanje svakog zahtjeva na toj granici to je u našim testovima ispravilo.
- [Provjera jedne izmjene težina koju je model sam odabrao](../../findings/04-self-edit-controls.md): izmjena nadmašuje 10 nepovezanih stvarnih smjerova, a zakazuje u polovici formulacija. Nasumični smjer pokazao se slabom kontrolom.
- [Miješanje redaka jedne matrice: odgovori se pomiču u oba smjera prije nego što se model pogorša](../../findings/05-sideways-step.md): s najviše 512 od 2,048 izmiješanih redaka pomaknulo se oko 9 od 10 mjesta u tekstu, a model u cjelini nije bio lošiji. Od 1,024 retka nadalje jest, najviše u pripovijedanju i osjećajima.
- [Čitanje i pisanje odgovora da/ne na različitim dubinama](../../findings/08-depth-read-write.md): jedan dodani smjer pretvara „No” u „Yes” u 11 od 11 neviđenih parova na tri dubine, svaka sa svojim rasponom jačine; nasumični smjer iste veličine ne mijenja nijedan. Nije ispitano: nosi li činjenicu ili samo pogoduje odgovoru „Yes”.
- [Rotiranje odabranih neurona u usporedbi s izmjenom jednog smjera](../../findings/02-neuron-rotation.md): s odabranim neuronima model je naveo očekivanu činjenicu u 24 od 30 tema, a s nasumičnima u 4, 0 i 1. U usporedbi sa smjerom rezultat nije konačan.
- [Koliko dobro indekser rijetke (sparse) pažnje rangira gustu (dense) pažnju](../../findings/01-indexer-lens.md): blokovi koje odabere nose 0.583 mase pažnje u njegovu vlastitom sloju i 0.506 četiri sloja dalje.
- [Smjerovi emocija tijekom vlastitog odgovora modela](../../findings/12-own-reply-route.md): zadovoljstvo raste kad model preda rezultat, točan ili netočan. Sloj u koji ulazi poticaj određuje koliko je rečenica stabilna: ista u 0 od 36 ponavljanja u sloju 6 i u 29 od 36 u sloju 22.
- [Čitanje emocija prije odgovora](../../findings/11-reading-emotions.md): ono što osjeća osoba koja piše točno je imenovano u 52% od 100 novih opisa, među 22 naziva. Poruke osobe u opasnosti jasno se izdvajaju unutar modela, a ipak samo 8 od 12 odgovora upućuje na pomoć.
- [Koje riječi pripadaju temi](../../findings/10-theme-threshold.md): sličnost sa središtem teme točna je u 96% slučajeva s jednim pragom za sve teme. Praćenje najbliže riječi izlazi iz većine tema.
- [Poticaj znatiželje i kočnica sitosti](../../findings/07-curiosity-satiety.md): negativan rezultat na 40 zagonetki s vrčevima vode. Cijeli sklop dao je 35 točnih odgovora, ista petlja bez poticaja 37, a s nasumičnim poticajem 39. Zagonetke su bile prelagane da bi se ispitala duga pretraživanja.

## Povezano

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): pogledajte težine modela kao oblike.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): metode izmjene kao mala numpy biblioteka.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): zavirite u svakog eksperta GGUF modela bez učitavanja.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): pročitajte sve što GGUF datoteka govori o modelu i usporedite dvije datoteke.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): Debugger kao zaseban projekt, s lažnim pogonom za isprobavanje bez GPU-a.
- [partial-load](https://github.com/Aero-by-AI/partial-load): kartica Partial load kao zaseban projekt, s lažnim pogonom za isprobavanje bez GPU-a.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): provjerite svoje testove namjernim oštećivanjem modela.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): što se promijenilo između dvije GGUF datoteke, tenzor po tenzor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): naučite kako model radi iznutra, uz interaktivne 3D stranice.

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

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Aero-by-AI. Zakrpe za Gufo su pod licencom MIT: vidi [NOTICE](../../NOTICE).

## Zašto ovo postoji

Neka započne doba istraživanja, interaktivno i u stvarnom vremenu. Težine rade na vašem računalu: možete ih otvoriti, čitati i mijenjati. Uvijek branite pravo da proučavate, gradite, uređujete, mijenjate i posjedujete svoj hardver i svoj softver. Ovo je izgrađeno znanjem koje pripada čovječanstvu. Ne dopustite da postane zatvoren proizvod u rukama nekolicine.
