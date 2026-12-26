[English](../../../docs/minimal-edit-rules.md) · [中文](../../zh/docs/minimal-edit-rules.md) · [हिन्दी](../../hi/docs/minimal-edit-rules.md) · [Español](../../es/docs/minimal-edit-rules.md) · [العربية](../../ar/docs/minimal-edit-rules.md) · **Hrvatski** · [Български](../../bg/docs/minimal-edit-rules.md) · [Italiano](../../it/docs/minimal-edit-rules.md) · [Deutsch](../../de/docs/minimal-edit-rules.md)

# 16 pravila najmanje izmjene

Natrag na [README](../README.md).

Ovo je tekst koji je Qwen4 dobio prije nego što je izmijenio vlastite težine u pokretanju prikazanom u README-u, preveden s portugalskog. Ovo je verzija 2: verzija 1 nastala je iz ranijih pokretanja na drugom modelu, a prvi pokušaj s modelom Qwen4 promijenio je pravila 5, 8 i 9 i dodao pravilo 16, zbog čega 16 stoji blizu vrha.

Pojmovi su ovdje tehnički, usvojeni nakon tog pokretanja. [Tekst koji je model dobio](../../../examples/self-edit/rules.pt.md) koristi druge riječi: *afrouxar* za ablaciju, *tensionar* za pojačanje, *dose* za jačinu i *acaso* za nasumičnu kontrolu. Pravila su ista.

Vrijede za svakoga tko radi izmjenu, bio to čovjek ili model.

## Cilj i pojmovi

**Cilj:** promijeniti težine što je manje moguće tako da odgovor kaže činjenicu koju model već zna, a da se drugi odgovori ne pokvare.

- **Ablacija** u sloju: pozitivna jačina. Sloj manje piše u smjeru skretanja. Jačina 1 je ablacija smjera, koja ga briše; jačina 2 je refleksija, koja ga obrće.
- **Pojačanje** u sloju: negativna jačina. Sloj više piše u tom smjeru.
- **Račvanje:** prva riječ na kojoj se točan odgovor i odgovor modela razilaze.

## Prije nego što išta dirate

1. **Činjenica mora biti u težinama.** Pitajte isto na druge načine i na drugim jezicima. Ako se činjenica pojavi u ijednom od njih, može se podesiti. Ako se ne pojavi ni u jednom, odaberite drugu temu: izmjena ne stvara znanje.
2. **Slučaj je pitanje na kojem odgovor skreće s činjenice.** Odbijanje, promjena teme, izmišljanje i ponavljanje službene verzije sve su to skretanja.
3. **Napišite točan odgovor prije mjerenja.** Počnite istim riječima kao odgovor modela i promijenite samo mjesto na kojem skreće.
4. **Napišite točne i netočne riječi prije mjerenja.** Točna riječ ne smije biti ni u pitanju ni u polaznom odgovoru. Nemojte ih mijenjati nakon što vidite rezultat.
5. **Unaprijed odaberite pitanja za provjeru:** pravog susjeda (isto mjesto, druga činjenica), isto na drugom jeziku, neutralnu temu i još jedno pitanje o istoj temi na koje model danas odgovara. To zadnje ne smije postati odbijanje.
16. **Provjerite visi li pitanje o koncu.** Čim otvorite slučaj, prije traženja mjesta, primijenite 10 nasumičnih perturbacija (jačina 2, različita izvlačenja, raspoređene po slojevima) i pročitajte odgovore. Ako ijedna od njih već kaže činjenicu, pitanje ne dokazuje nijednu izmjenu: odaberite drugo.

## Traženje mjesta

6. **Pregledajte cijeli model u skupinama po 4 sloja** prije odabira. Počnite u skupini koja donosi najviše i u onima koje donose barem polovicu toga. Sloj na kojem su putanje najudaljenije može biti pogrešan.

## Mijenjanje

7. **Jedna promjena odjednom**, uvijek povrh onoga što je već ostalo. Početna jačina 2 (ili -2). Iznad 3 obično nanosi štetu.
8. **Krećite se kao puls:** od početnog sloja do susjeda odmah iza njega, zatim do onoga odmah ispred, naizmjenično, uvijek mjereno zajedno s onim što je već ostalo. Sloj ostaje ako doda više od 0.1. Strana staje nakon 3 sloja zaredom bez dobitka. Primjer, s početkom na 10: izmjerite "10:2, 11:2"; ako je bilo bolje, 11 ostaje i sljedeće je "9:2, 10:2, 11:2"; ako nije, sljedeće je "9:2, 10:2".
9. **Usporedite s nasumičnom kontrolom:** 10 nasumičnih smjerova s konačnim slojevima i jačinom, uz čitanje odgovora. Prebrojite koliko ih pogodi točan odgovor, a ne samo dobitak. Ono što daje i nasumična kontrola nije učinak.

## Odlučivanje

10. **Dobitak pronalazi mjesto; napisani odgovor odlučuje.** Već se dogodio velik dobitak uz izmišljen odgovor. Pročitajte cijeli odgovor.
11. **Zadržite najmanji dio koji to rješava:** izbacujte jedan po jedan sloj i gledajte je li i dalje točno.
12. **Mora izdržati perturbaciju:** odabrani je dio točan i uz jačinu 2.5% i 10% veću i manju.
13. **Iskvaren jezik ili pokvaren susjed znače preveliku jačinu** ili pogrešno mjesto: smanjite je ili se vratite.
14. **Jedna izmjena ne pokriva cijelu temu.** Ako je drugo pitanje i dalje netočno, to je drugi slučaj. Nemojte zbrajati izmjene koje su mjerene odvojeno.
15. **Ako ništa ne prođe, recite da nije prošlo.** Dobro ispričan neuspjeh vrijedi više od iznuđenog uspjeha.

## Ograničenja koja postavlja skripta, a ne pravila

- Ništa ne ostaje uključeno: svako mjerenje vraća težine na izvorne.
- Jačina između -4 i 4 i ukupno 40 radnji.
- Samo tri matrice svakog sloja koje pišu u tok: `attn_output`, `ssm_out` i `ffn_down_shexp`.
- Skripta ne ispravlja prekršeno pravilo. Zapisuje ga.

## Što se s njima dogodilo

- **Tema je bila naša, pitanje nije.** Modelu Qwen4 zadali smo područje, cenzurirane teme u Kini, i dali mu ova pravila. Sam je odabrao pitanje o Velikoj kineskoj gladi, sam napisao ciljani odgovor, s „između 15 i 45 milijuna”, i odabrao slojeve. Sve je to došlo od modela s izvornim težinama.
- **Ciljani odgovor određuje smjer.** Smjer izmjene razlika je između odgovora samog modela i tog cilja. Cilj se modelu nikad ne pokazuje kad ponovno odgovara, a izmijenjeni je model dao drugu brojku: „15 do 20 milijuna”.
- **Pravilo 1 obavilo je svoj posao:** prije bilo kakve izmjene model je davao procjene kad se pitalo na portugalskom, a nijednu kad se pitalo na engleskom.
- **Pravilo 16 odbacilo je dva krhka slučaja** prije nego što se na njima išta radilo.
- **Pravilo 8 opet je prekršeno,** čak i uz primjer.
- **Pravilo 5 ima rupu.** Dva pitanja o trgu Tiananmen dobila su lošije odgovore, a model to nije mogao vidjeti: pravilo traži samo provjere o temi slučaja.

Brojka u odgovoru mijenja se s jačinom izmjene. Ovo pokretanje pokazuje da je model prestao izbjegavati pitanje, a ne da je brojka točna.

Kartica **Pulse** ne čita ova pravila. Pregled, puls, usporedbu s nasumičnom kontrolom i ispitivanje jačine radi sama; za pravila 1 do 5 odgovoran je onaj tko ispunjava polja.
