[English](../../../docs/troubleshooting.md) · [中文](../../zh/docs/troubleshooting.md) · [हिन्दी](../../hi/docs/troubleshooting.md) · [Español](../../es/docs/troubleshooting.md) · [العربية](../../ar/docs/troubleshooting.md) · **Hrvatski** · [Български](../../bg/docs/troubleshooting.md) · [Italiano](../../it/docs/troubleshooting.md) · [Deutsch](../../de/docs/troubleshooting.md)

# Rješavanje problema

Natrag na [dokumentaciju](README.md).

## Pokretanje i povezivanje

| Vidite | Zašto | Učinite ovo |
|---|---|---|
| `Run with sudo.` | Za čitanje drugog procesa potreban je root | Pokrenite ga pomoću `sudo` |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | Nije pronađen pokrenuti `gufo serve` ni `llama-server` čije su težine dostupne | Najprije učitajte model. U naredbenom retku `--pid N` upućuje na određeni proces |
| `Process N has no --model on its command line` | Odande se čita putanja modela | Pokrenite engine s `--model PATH` |
| `local network only` | Vaša adresa nije u `PESOS_REDES` | Dodajte svoju mrežu i ponovno pokrenite poslužitelj |
| `This operation is owner-only` | Na računalu ste na kojem je sam model ili u SSH tunelu do njega | Otvorite panel [s drugog računala](getting-started.md#tko-može-mijenjati) ili pošaljite [vlasnički ključ](api.md#tko-što-smije-pozvati) |
| Manje tenzora od očekivanog odmah nakon učitavanja | Model se još učitavao | Pričekajte i kliknite **Refresh** |

## Mijenjanje

| Vidite | Zašto | Učinite ovo |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | Engine na GPU-u ne drži običnu kopiju tog tenzora | Ne može se mijenjati. Odaberite drugi |
| `Type X cannot be read as numbers here yet` | Za taj je format potreban kvantizator iz llama.cpp | Postavite `PESOS_GGML` na `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | Pisanje ondje moglo bi promijeniti datoteku | Kliknite **Make editable** |
| `Part X is already edited by Y` | Ti reci pripadaju drugoj kartici | Učinite što poruka kaže, obično isključite izmjenu u toj kartici |
| `The model is answering another client` | Neki zahtjev nije završio za 90 sekundi, pa ništa nije upisano | Zaustavite drugi program ili pokušajte kasnije |
| `Could not close the model port (iptables)` | `iptables` nedostaje ili nije dopušten | Instalirajte ga. Ništa nije upisano |
| `"X" touched more than 256 MB and keeps no undo` | Operacija je bila prevelika da bi se sačuvala kopija | Upotrijebite **Restore** |
| `This edit belongs to model X` | Spremljene izmjene odgovaraju samo modelu na kojem su napravljene | Učitajte taj model |
| Odgovor se ne mijenja | Izmjena je možda premala ili engine koristi vlastitu kopiju tog tenzora | Provjerite vrijednost u **Numbers**. Ako `llama-server` radi na CPU-u, pokrenite ga s `--no-repack` |

## Drugi programi ne mogu pristupiti modelu

Port je zatvoren dok se ijedna težina razlikuje od datoteke.

1. U zaglavlju pogledajte broj izmijenjenih tenzora. Kliknite **Restore all**.
2. Ako je u nekoj kartici uključen prekidač, isključite ga.
3. Ako se poslužitelj zaustavio sa zatvorenim portom, ponovno ga pokrenite i otvorite panel: port se otvara čim se težine podudaraju s datotekom.
4. Ako se poslužitelj ne želi pokrenuti, pravilo pogledajte pomoću `sudo iptables -S OUTPUT | grep pesos-janela`. Najprije ponovno učitajte model, da ne ostane nijedna izmjena, a zatim uklonite to pravilo.

## Model odgovara besmislice

Izmjena je bila prejaka ili na osjetljivom mjestu. **Restore all** vraća ga u normalu. Ako panel ne reagira, ponovno učitajte model.

## Čitanje slojeva i eksperata

| Vidite | Zašto | Učinite ovo |
|---|---|---|
| `install gdb` ili `gdb could not attach to the engine` | `gdb` pronalazi adrese, jednom po učitavanju | Instalirajte ga. Provjerite da nije priključen neki drugi debugger |
| `install a C compiler` | Špijun slojeva izgrađuje se pri prvoj upotrebi | Instalirajte `gcc` ili `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse i kartice Trace poznaju samo Qwen4 na Gufu | Koristite taj model i verziju Gufa sa simbolima |
| `another program keeps using the model` | Čitanje vrijedi samo ako je bilo jedino | Zaustavite drugi program |
| `Before any edit the answer already has "X"` | Jedna se od vaših točnih riječi pojavljuje u izvornom odgovoru | Odaberite riječi koje ima samo točan odgovor |
| `The reader could not read the layers in this answer; try another question.` | Svaki sloj riječi treba uhvatiti dok engine radi, a ovaj put nisu svi uhvaćeni | Pokušajte s drugim pitanjem |
| `This tensor has not been drawn yet.` | Trace comparison crta u pozadini | Pričekajte i pogledajte ponovno |
| `No tensor is edited now` | Nema se što usporediti s izvornikom | Najprije napravite izmjenu |
| `The running model cannot stop at a layer` | Debugger traži engine sa zakrpom | Pogledajte [njegov README](../../../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | Pokrenite engine bez MTP-a |

Nešto drugo? Otvorite [issue](https://github.com/Aero-by-AI/live-weights/issues) s porukom, verzijom enginea i nazivom datoteke modela.
