[English](../../../docs/getting-started.md) · [中文](../../zh/docs/getting-started.md) · [हिन्दी](../../hi/docs/getting-started.md) · [Español](../../es/docs/getting-started.md) · [العربية](../../ar/docs/getting-started.md) · **Hrvatski** · [Български](../../bg/docs/getting-started.md) · [Italiano](../../it/docs/getting-started.md) · [Deutsch](../../de/docs/getting-started.md)

# Prvi koraci

Natrag na [dokumentaciju](README.md).

## Što vam treba

- Linux i root. Poslužitelj čita i piše memoriju drugog procesa.
- Python 3 s modulom `venv`.
- GGUF model koji je već učitao [Gufo](https://github.com/gufo-org/gufo) na GPU, ili `llama-server` iz [llama.cpp](https://github.com/ggml-org/llama.cpp) na GPU (ispitano s Vulkanom) ili CPU. Većina rada obavljena je s Gufom 0.42 i modelom Qwen4-35B-A3B Q8_0; [neki alati rade samo ondje](../README.md#ograničenja). Na CPU-u pokrenite `llama-server` s `--no-repack`; gumb **Make editable** treba `gdb`.
- `iptables` i `ss`. Poslužitelj ih koristi da druge programe drži podalje od modela dok se mijenja.

Samo za neke alate:

| Alat | Treba još |
|---|---|
| Uređivanje K-quant formata (Q4_K, Q5_K...) i formata Q4_0 do Q5_1 | `libggml-base.so` iz llama.cpp |
| Prikaz eksperata koje je pitanje koristilo, u kartici Weight editor | `gdb` |
| Pulse i dvije kartice Trace | `gdb` i prevoditelj za C (`gcc` ili `clang`) |
| Debugger | Gufo izgrađen s [ovom zakrpom](../../../engine/gufo-debugger) |
| Partial load: premještanje slojeva, snimanje eksperata | Gufo izgrađen s [ovom zakrpom](../../../engine/gufo-residency) |
| Kartice Trace, Agent sandbox | `systemd` |
| Agent sandbox | Program agenta |

## Instalacija

```sh
git clone https://github.com/Aero-by-AI/live-weights
cd live-weights
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Pokretanje

Najprije učitajte svoj model. Zatim:

```sh
sudo venv/bin/python -u live_weights_server.py
```

Panel je na portu 8198. Uz `llama-server` panel čita port iz naredbenog retka enginea (8080 ako nije naveden). Uz Gufo se API modela očekuje na `127.0.0.1:8091`; ako je vaš drukčiji, promijenite `MODELO_API` u `live_weights_server.py` i `PORTA_MODELO` u `sandbox.py`.

## Tko može mijenjati

Ovo je dio koji iznenadi ljude. Preglednik **na istom računalu na kojem je model može gledati, ali ne i mijenjati**. Ondje možda i sam model radi kao agent, pa poslužitelj ne uzima lokalne zahtjeve kao da dolaze od vas. I SSH tunel računa se kao lokalni pristup.

Mijenjati možete na dva načina:

1. **S drugog računala.** Pri pokretanju poslužitelja dopustite njegovu mrežu, a zatim s njega otvorite `http://MACHINE:8198/`:
   ```sh
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py
   ```
   Svako drugo računalo u mrežama koje navedete može mijenjati, bez lozinke. Navedite samo mreže kojima vjerujete ili jednu adresu, na primjer `192.168.1.20/32`.
2. **Iz skripte na istom računalu,** s vlasničkim ključem. Pogledajte [vodič za API](api.md#tko-što-smije-pozvati).

Prema zadanim postavkama povezati se može jedino računalo na kojem poslužitelj radi, pa svježa instalacija dopušta razgledavanje i ništa ne mijenja.

## Vaša prva izmjena

1. Otvorite panel s drugog računala. Zaglavlje pokazuje model, koliko se tenzora može mijenjati i što je sada izmijenjeno.
2. U kartici **Weight editor** upišite pitanje pod **Test on the model** i postavite ga. Zapamtite odgovor.
3. U filtar upišite `ffn_down_shexp` i odaberite sloj u sredini modela.
4. Odaberite **multiply by**, `0.5`, na **whole tensor**, i kliknite **Apply**.
5. Ponovno postavite isto pitanje. Ponovno učitavanje nije potrebno.
6. Kliknite **Undo** ili **Restore this tensor**. Zaglavlje bi trebalo pokazivati 0 izmijenjenih tenzora.

Dok se ijedna težina razlikuje od datoteke, drugi programi na računalu ne mogu pristupiti modelu. Port se ponovno otvara trenutak nakon što se sve vrati.

## Poništavanje, uvijek

| Želite | Upotrijebite |
|---|---|
| Vratiti se jedan korak | **Undo**. Čuva zadnjih 40 operacija, svaku do 256 MB |
| Vratiti jedan tenzor | **Restore this tensor** |
| Vratiti sve | **Restore all** |
| Provjeriti je li se sve vratilo | **Check restore**, u Weight editoru. Odvojeno prikazuje težine, odgovore modela i spremljeno stanje panela. Za odgovore prije uređivanja jednom kliknite **Save reference** |
| Početi ispočetka, što god se dogodilo | Ponovno učitajte model. Izmjene žive samo u njegovoj memoriji |

U GGUF datoteku piše se samo ako upotrijebite **Export to the GGUF**.

## Neka stalno radi

[`deploy/live-weights.service`](../../../deploy/live-weights.service) primjer je jedinice za systemd. Prilagodite putanje i `PESOS_REDES`, kopirajte je u `/etc/systemd/system/` i omogućite.

## Postavke

| Varijabla | Zadano | Značenje |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | Mreže koje smiju otvoriti panel, odvojene zarezom |
| `PESOS_GGML` | ništa | Putanja do `libggml-base.so`. Može se staviti i u `lib/` |
| `PESOS_SKILL` | `skill/SKILL.md` | Upute koje dobiva agent u sandboxu |
| `PESOS_AGENTE` | `claude` u PATH-u | Program agenta koji se pokreće u sandboxu |
| `PESOS_API` | `http://127.0.0.1:8198/api/` | Gdje `mcp_server.py` pronalazi panel |
| `PESOS_EXPORTS` | `exports/` | Kamo idu izvezene kopije modela |
| `LIVE_WEIGHTS_URL` | ništa | Adresa enginea, kad panel ne može do njega preko njegova porta (kontejner, drugo računalo). Ako proces enginea nije na ovom računalu, možete postavljati pitanja, ali ne i mijenjati težine |
| `LIVE_WEIGHTS_START` | ništa | Naredba koja pokreće model, na primjer `systemctl start my-model`. **Prepare for editing** je izvršava kad model ne radi. Bez nje model pokrećete sami |
| `LIVE_WEIGHTS_MODEL` | ništa | Naziv modela koji se šalje engineu, umjesto onoga koji sam javlja |
| `LIVE_WEIGHTS_API_KEY` | ništa | API ključ enginea, ako ga traži |
| `HF_TOKEN` | ništa | Hugging Face token za modele s ograničenim pristupom u kartici **Fine-tune changes**. Šalje se samo na huggingface.co |

Dalje: [što radi svaka kartica](tabs.md).
