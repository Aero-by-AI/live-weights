[English](../../../docs/troubleshooting.md) · [中文](../../zh/docs/troubleshooting.md) · [हिन्दी](../../hi/docs/troubleshooting.md) · [Español](../../es/docs/troubleshooting.md) · [العربية](../../ar/docs/troubleshooting.md) · [Hrvatski](../../hr/docs/troubleshooting.md) · **Български** · [Italiano](../../it/docs/troubleshooting.md) · [Deutsch](../../de/docs/troubleshooting.md)

# Отстраняване на проблеми

Обратно към [документацията](README.md).

## Стартиране и свързване

| Виждате | Защо | Какво да направите |
|---|---|---|
| `Run with sudo.` | За четене на друг процес е нужен root | Стартирайте със `sudo` |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | Не е намерен работещ `gufo serve` или `llama-server` с достъпни тегла | Първо заредете модела. На командния ред `--pid N` посочва процес |
| `Process N has no --model on its command line` | Пътят до модела се чете оттам | Стартирайте енджина с `--model PATH` |
| `local network only` | Адресът ви не е в `PESOS_REDES` | Добавете мрежата си и рестартирайте сървъра |
| `This operation is owner-only` | Вие сте на машината на самия модел или в SSH тунел към нея | Отворете панела [от друг компютър](getting-started.md#кой-може-да-редактира) или изпратете [ключа на собственика](api.md#кой-какво-може-да-извиква) |
| По-малко тензори от очакваното веднага след зареждане | Моделът още се е зареждал | Изчакайте и натиснете **Refresh** |

## Редактиране

| Виждате | Защо | Какво да направите |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | Енджинът не пази обикновено копие на този тензор на GPU | Не може да се редактира. Изберете друг |
| `Type X cannot be read as numbers here yet` | За този формат е нужен квантизаторът на llama.cpp | Насочете `PESOS_GGML` към `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | Писането там може да промени файла | Натиснете **Make editable** |
| `Part X is already edited by Y` | Тези редове принадлежат на друг раздел | Направете каквото пише в съобщението, обикновено изключете редакцията в онзи раздел |
| `The model is answering another client` | Заявка не е приключила за 90 секунди, затова нищо не е записано | Спрете другата програма или опитайте по-късно |
| `Could not close the model port (iptables)` | `iptables` липсва или не е разрешен | Инсталирайте го. Нищо не е записано |
| `"X" touched more than 256 MB and keeps no undo` | Операцията е твърде голяма, за да се пази копие | Използвайте **Restore** |
| `This edit belongs to model X` | Запазените редакции стават само за модела, на който са направени | Заредете този модел |
| Отговорът не се променя | Редакцията може да е твърде малка или енджинът да използва собствено копие на този тензор | Проверете стойността в **Numbers**. При `llama-server` на CPU го стартирайте с `--no-repack` |

## Другите програми нямат достъп до модела

Портът е затворен, докато някое тегло се различава от файла.

1. Вижте броя на редактираните тензори в заглавната част. Натиснете **Restore all**.
2. Ако в някой раздел има включен превключвател, изключете го.
3. Ако сървърът е спрял със затворен порт, стартирайте го отново и отворете панела: портът се отваря, щом теглата съвпаднат с файла.
4. Ако сървърът не иска да стартира, вижте правилото със `sudo iptables -S OUTPUT | grep pesos-janela`. Първо презаредете модела, за да не остане редакция, и тогава премахнете това правило.

## Моделът отговаря безсмислици

Редакцията е била твърде силна или на чувствително място. **Restore all** го връща към нормалното. Ако панелът не отговаря, презаредете модела.

## Четене на слоеве и експерти

| Виждате | Защо | Какво да направите |
|---|---|---|
| `install gdb` или `gdb could not attach to the engine` | `gdb` намира адресите, веднъж на зареждане | Инсталирайте го. Проверете дали не е закачен друг дебъгер |
| `install a C compiler` | Шпионинът на слоевете се компилира при първото използване | Инсталирайте `gcc` или `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse и разделите Trace познават само Qwen4 с Gufo | Използвайте този модел и компилация на Gufo със символите ѝ |
| `another program keeps using the model` | Четенето се зачита само ако е било единственото | Спрете другата програма |
| `Before any edit the answer already has "X"` | Една от верните ви думи се появява в оригиналния отговор | Изберете думи, които има само във верен отговор |
| `The reader could not read the layers in this answer; try another question.` | Всеки слой на думата трябва да се улови, докато енджинът работи, а този път не е станало | Опитайте с друг въпрос |
| `This tensor has not been drawn yet.` | Trace comparison чертае във фонов режим | Изчакайте и погледнете отново |
| `No tensor is edited now` | Няма какво да се сравни с оригинала | Първо направете редакция |
| `The running model cannot stop at a layer` | За Debugger е нужен енджинът с пач | Вижте [неговия README](../../../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | Стартирайте енджина без MTP |

Нещо друго? Отворете [issue](https://github.com/Aero-by-AI/live-weights/issues) със съобщението, версията на енджина и името на файла на модела.
