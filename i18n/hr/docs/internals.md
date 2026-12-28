[English](../../../docs/internals.md) · [中文](../../zh/docs/internals.md) · [हिन्दी](../../hi/docs/internals.md) · [Español](../../es/docs/internals.md) · [العربية](../../ar/docs/internals.md) · **Hrvatski** · [Български](../../bg/docs/internals.md) · [Italiano](../../it/docs/internals.md) · [Deutsch](../../de/docs/internals.md)

# Kako radi

Natrag na [dokumentaciju](README.md).

## Pronalaženje težina

1. Poslužitelj traži pokrenut `gufo serve` ili `llama-server` koji ima mapiranu memoriju GPU-a ili, na CPU-u, samu GGUF datoteku, i iz njegova naredbenog retka čita putanju modela.
2. Čita zaglavlje GGUF datoteke: naziv, vrstu, oblik i položaj svakog tenzora.
3. Uspoređuje početak svakog bloka memorije GPU-a u `/proc/PID/maps` s početkom svakog tenzora u datoteci. Podudaranje se prihvaća samo ako su početak, sredina i kraj isti.
4. Adrese se čuvaju u `/var/tmp/pesos_vivo/PID.json` dok se model ponovno ne učita.

Tenzor bez podudaranja ne može se ni čitati ni mijenjati. To se događa kad ga engine pretvori pri učitavanju, drži na CPU-u ili sprema zajedno s drugima. Na modelu Qwen4-35B-A3B Q8_0 s Gufom pronađeno je 648 od 882: 34.4 GB, među njima matrice eksperata, pažnje i prostora stanja.

S `llama-server` pretraga obuhvaća i tenzore spakirane unutar većeg bloka te modele koji iz datoteke rade na CPU-u. U tom zadnjem slučaju memorija je sama datoteka, pa se izmjene odbijaju dok ne kliknete **Make editable**, čime se ona zamjenjuje privatnom kopijom unutar procesa.

## Mijenjanje broja

Težine su spremljene u komprimiranim blokovima. Da bi promijenio jednu vrijednost, poslužitelj pročita blok, pretvori ga u brojeve, primijeni promjenu, ponovno ga komprimira u istom formatu i upiše kroz `/proc/PID/mem`. Već je sljedeća riječ koju model izračuna koristi.

Spremljena se vrijednost može malo razlikovati od one koju ste tražili jer blok ima malo bitova. Uređivač pokazuje obje. F32, F16, BF16 i Q8_0 upisuju se izravno; za ostale vrste potreban je `libggml-base.so`.

## Vraćanje na izvorno

Izvornik je uvijek GGUF datoteka. **Restore** kopira njezine bajtove preko memorije. **Undo** čuva bajtove od prije svake operacije u memoriji samog poslužitelja, pa se gube kad se poslužitelj ponovno pokrene. Restore se ne gubi.

## Razdvajanje izmjena

- **Jedan posao odjednom.** Posao koji piše u težine ili mjeri s njima uzima rezervaciju za cijelo svoje trajanje. Nitko ne čeka u redu: drugi se posao odbija.
- **Svaki redak ima vlasnika.** Panel bilježi koja je kartica izmijenila koje retke. Kartica ne može pisati preko redaka druge kartice, a kad je isključite, vraća samo svoje.
- **Port modela zatvara se tijekom izmjena.** Prvi upis dodaje pravilo za `iptables` koje drugim lokalnim programima blokira port 8091. Poslužitelj najprije čeka do 90 sekundi da završe zahtjevi u tijeku; ako ne završe, ništa se ne upisuje. Port se ponovno otvara kad se sve težine podudaraju s datotekom. Prolaze samo procesi samog roota, a pravilo obuhvaća samo lokalne veze. Vrijedi samo za port 8091: ako je engine na drugom portu, drugi programi i tijekom izmjene mogu doći do modela.

## Čitanje modela dok razmišlja

| Što | Kako | Koristi |
|---|---|---|
| Eksperti koje je odabrao router | `gdb` jednom po učitavanju pronađe adresu; zatim se memorija čita tijekom zahtjeva | Weight editor |
| Stanje na kraju svakog sloja | [`engine/layer-spy`](../../../engine/layer-spy/README.md), s adresama pronađenima na isti način | Pulse, Activation trace, Trace comparison |
| Zaustavljanje i mijenjanje stanja | [Zakrpa u engineu](../../../engine/gufo-debugger/README.md) | Debugger |

Prva dva zaustave engine na otprilike jednu sekundu, jednom po učitavanju.

## Mjerenje izmjene

- **Ista pitanja, prije i poslije,** pri temperaturi 0 s fiksnim seedom.
- **Nasumična kontrola:** ista promjena s nasumičnim smjerom ili nasumičnim ekspertima. Ako učini isto, smjer nije bio uzrok.
- **Izdvojena pitanja** u karticama Validation i Agent sandbox. Nisu korištena za izradu izmjene i postavljaju se jednom.
- **Statistika:** egzaktni McNemarov test za uparene odgovore, Holm za veći broj testova. Odlučuje kod, a ne model.

## Kavez

Sesija agenta pokreće se pomoću `systemd-run` kao privremeni korisnik, bez mreže, bez početne mape i sa sustavom samo za čitanje. Jedan socket vodi do pristupnika koji zahtjeve prosljeđuje modelu i kratkom popisu operacija panela. Pristupnik broji izmjene, traži hipotezu i predviđanje te sve bilježi u `/var/lib/pesos-gaiola`.

## Gdje se što čuva

| Mjesto | Sadržaj |
|---|---|
| `/etc/pesos-vivo/pesos-dono.chave` | Vlasnički ključ, može ga čitati root |
| `/var/tmp/pesos_vivo/` | Adrese i popis izmjena za svako učitavanje modela |
| `diario.jsonl` | Dnevnik izmjena i mjerenja |
| `edicoes/` | Izmjene spremljene u kartici Weight editor |
| `exports/` | Kopije modela napravljene s **Export to the GGUF**, svaka u svojoj mapi |
| `trace/nuvens/`, `trace/cache/` | Crteži tenzora i druge datoteke koje kartice Trace mogu ponovno izraditi |
| Po jedna mapa za svaku karticu, na primjer `answer_edit/` ili `pulse/` | Što je ta kartica spremila |
| `/var/lib/pesos-gaiola/` | Dnevnici sesija agenta |

Sve mape s ovog popisa koje pripadaju samom projektu navedene su u `.gitignore`.
