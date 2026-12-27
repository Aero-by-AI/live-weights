[English](../../../docs/README.md) · [中文](../../zh/docs/README.md) · [हिन्दी](../../hi/docs/README.md) · [Español](../../es/docs/README.md) · [العربية](../../ar/docs/README.md) · **Hrvatski** · [Български](../../bg/docs/README.md) · [Italiano](../../it/docs/README.md) · [Deutsch](../../de/docs/README.md)

# Dokumentacija

Počnite ovdje ako želite koristiti live-weights, upravljati njime iz skripte ili ga mijenjati. Što je projekt, piše u [glavnom README-u](../README.md).

| Vodič | Pročitajte ga da biste |
|---|---|
| [Prvi koraci](getting-started.md) | Instalirali alat, otvorili panel, napravili prvu izmjenu i poništili je |
| [Kartice](tabs.md) | Znali što radi svaka kartica, korak po korak, i što ostavlja uključeno |
| [Kako radi](internals.md) | Razumjeli kako se model koji radi pronalazi, mijenja i vraća |
| [HTTP API, naredbeni redak i MCP](api.md) | Upravljali njime iz skripte ili povezali agenta |
| [Rješavanje problema](troubleshooting.md) | Pronašli poruku o pogrešci |
| [Mijenjanje koda](development.md) | Dodali karticu, pokrenuli testove |
| [Što radi koja datoteka](files.md) | Snašli se u repozitoriju |

O pojedinim alatima:

- [Djelomično učitavanje](partial-load.md)
- [16 pravila najmanje izmjene](minimal-edit-rules.md)
- [Točke prekida na slojevima za Gufo](../../../engine/gufo-debugger/README.md) i [njihov protokol](../../../engine/gufo-debugger/PROTOCOL.md)
- [Snimanje pažnje, isključivanje glava i guranje stanja za Gufo](../../../engine/gufo-capture/README.md)
- [Premještanje slojeva i snimanje korištenja eksperata](../../../engine/gufo-residency/README.md)
- [Špijun slojeva](../../../engine/layer-spy/README.md)
- [Primjer: zamjena odgovora](../../../examples/answer-swap/README.md)
- [Primjer: model bira izmjenu vlastitih težina](../../../examples/self-edit/README.md)

## Pojmovi koji se ovdje koriste

| Pojam | Značenje |
|---|---|
| Tenzor | Jedan imenovani blok težina, na primjer `blk.20.ffn_down_shexp.weight`. `blk.20` je sloj 20 |
| Redak, stupac, blok | Položaj unutar tenzora. U tenzorima eksperata svaki je blok jedan ekspert |
| Ekspert | Jedna od malih mreža u sloju mixture-of-experts modela. Router ih za svaku riječ odabire nekoliko |
| Smjer | Popis brojeva, po jedan za svaku dimenziju stanja modela. Ukloniti ga znači da sloj prestaje pisati duž njega |
| Jačina | Koliko daleko izmjena ide duž smjera. 0 je bez promjene, 1 je ablacija, 2 je refleksija |
| Ablacija | Uklanjanje smjera iz onoga što sloj piše. Pri jačini 2 smjer se umjesto toga obrće: refleksija |
| Pojačanje | Suprotno: sloj više piše duž smjera |
| Nasumična kontrola | Ista izmjena s nasumičnim smjerom ili nasumičnim brojevima. Učinak koji ima i kontrola nije učinak |
| Vraćanje | Kopiranje izvornih bajtova natrag iz GGUF datoteke |
