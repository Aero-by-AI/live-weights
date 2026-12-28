[English](../../../docs/troubleshooting.md) · [中文](../../zh/docs/troubleshooting.md) · **हिन्दी** · [Español](../../es/docs/troubleshooting.md) · [العربية](../../ar/docs/troubleshooting.md) · [Hrvatski](../../hr/docs/troubleshooting.md) · [Български](../../bg/docs/troubleshooting.md) · [Italiano](../../it/docs/troubleshooting.md) · [Deutsch](../../de/docs/troubleshooting.md)

# Troubleshooting

वापस [documentation](README.md) पर।

## चालू करना और connect करना

| आपको क्या दिखता है | क्यों | क्या करें |
|---|---|---|
| `Run with sudo.` | दूसरे process को पढ़ने के लिए root चाहिए | `sudo` के साथ चालू करें |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | ऐसा कोई चलता हुआ `gufo serve` या `llama-server` नहीं मिला जिसके weights तक पहुँचा जा सके | पहले मॉडल लोड करें। Command line पर `--pid N` से किसी process को चुना जा सकता है |
| `Process N has no --model on its command line` | मॉडल का path वहीं से पढ़ा जाता है | इंजन को `--model PATH` के साथ चालू करें |
| `local network only` | आपका address `PESOS_REDES` में नहीं है | अपना नेटवर्क जोड़ें और सर्वर restart करें |
| `This operation is owner-only` | आप मॉडल वाली मशीन पर ही हैं, या उस तक जाने वाले SSH tunnel में | पैनल को [दूसरे कंप्यूटर से](getting-started.md#कौन-edit-कर-सकता-है) खोलें, या [owner key](api.md#कौन-क्या-call-कर-सकता-है) भेजें |
| लोड के तुरंत बाद उम्मीद से कम tensor | मॉडल अभी लोड हो रहा था | रुकें और **Refresh** पर क्लिक करें |

## Edit करना

| आपको क्या दिखता है | क्यों | क्या करें |
|---|---|---|
| `"X" was not found: it lives on the CPU or is a small tensor...` | इंजन उस tensor की कोई सादी copy GPU पर नहीं रखता | इसे edit नहीं किया जा सकता। कोई दूसरा चुनें |
| `Type X cannot be read as numbers here yet` | उस फ़ॉर्मैट के लिए llama.cpp का quantizer चाहिए | `PESOS_GGML` में `libggml-base.so` का path दें |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | वहाँ लिखने से फ़ाइल बदल सकती है | **Make editable** पर क्लिक करें |
| `Part X is already edited by Y` | वे rows किसी दूसरे टैब की हैं | Message जो कहता है वह करें; आम तौर पर उस टैब में उसे बंद करना होता है |
| `The model is answering another client` | कोई request 90 सेकंड में पूरी नहीं हुई, इसलिए कुछ नहीं लिखा गया | दूसरा प्रोग्राम बंद करें या बाद में फिर कोशिश करें |
| `Could not close the model port (iptables)` | `iptables` मौजूद नहीं है या उसकी अनुमति नहीं है | इसे install करें। कुछ नहीं लिखा गया |
| `"X" touched more than 256 MB and keeps no undo` | Operation इतना बड़ा था कि उसकी copy नहीं रखी जा सकी | **Restore** इस्तेमाल करें |
| `This edit belongs to model X` | Save किए गए edit सिर्फ़ उसी मॉडल पर फ़िट होते हैं जिस पर वे बने थे | वह मॉडल लोड करें |
| जवाब नहीं बदलता | शायद edit बहुत छोटा है, या इंजन उस tensor की अपनी copy इस्तेमाल करता है | **Numbers** में value जाँचें। CPU पर `llama-server` हो, तो उसे `--no-repack` के साथ चालू करें |

## दूसरे प्रोग्राम मॉडल तक नहीं पहुँच पा रहे

जब तक कोई भी weight फ़ाइल से अलग है, पोर्ट बंद रहता है।

1. Header में edit किए गए tensor की संख्या देखें। **Restore all** पर क्लिक करें।
2. किसी टैब में कोई स्विच चालू हो, तो उसे बंद करें।
3. अगर सर्वर पोर्ट बंद रहते हुए रुक गया, तो उसे फिर चालू करें और पैनल खोलें: weights फ़ाइल से मेल खाते ही पोर्ट खुल जाता है।
4. अगर सर्वर चालू ही नहीं होता, तो `sudo iptables -S OUTPUT | grep pesos-janela` से rule देखें। पहले मॉडल को reload करें, ताकि कोई edit न बचे, फिर वह rule हटाएँ।

## मॉडल बेमतलब जवाब दे रहा है

Edit की strength बहुत ज़्यादा थी या वह किसी नाज़ुक जगह पर था। **Restore all** इसे ठीक कर देता है। पैनल जवाब न दे, तो मॉडल को reload करें।

## लेयर और expert पढ़ना

| आपको क्या दिखता है | क्यों | क्या करें |
|---|---|---|
| `install gdb` या `gdb could not attach to the engine` | `gdb` address ढूँढता है, हर लोड पर एक बार | इसे install करें। देखें कि कोई दूसरा debugger attach न हो |
| `install a C compiler` | Layer spy पहली बार इस्तेमाल पर build होता है | `gcc` या `clang` install करें |
| `this engine has no qwen4exp model family, or its symbols were stripped` | Pulse और Trace टैब सिर्फ़ Gufo पर Qwen4 को जानते हैं | वही मॉडल इस्तेमाल करें, और Gufo का ऐसा build जिसमें symbols हों |
| `another program keeps using the model` | Reading तभी गिनी जाती है जब मॉडल पर कोई और काम न चल रहा हो | दूसरा प्रोग्राम बंद करें |
| `Before any edit the answer already has "X"` | आपका कोई सही शब्द मूल जवाब में ही आ जाता है | ऐसे शब्द चुनें जो सिर्फ़ सही जवाब में हों |
| `The reader could not read the layers in this answer; try another question.` | इंजन के काम करते-करते शब्द की हर लेयर पकड़नी होती है, और इस बार वे पकड़ में नहीं आईं | दूसरा सवाल आज़माएँ |
| `This tensor has not been drawn yet.` | Trace comparison चित्र background में बनाता है | रुकें और फिर देखें |
| `No tensor is edited now` | मूल से तुलना करने के लिए कुछ है ही नहीं | पहले कोई edit करें |
| `The running model cannot stop at a layer` | Debugger को patch किया हुआ इंजन चाहिए | [उसका README](../../../engine/gufo-debugger/README.md) देखें |
| `Stopping does not work with MTP drafting on` | | इंजन को MTP के बिना चालू करें |

कुछ और है? Message, इंजन का version और मॉडल फ़ाइल का नाम लिखकर एक [issue](https://github.com/Aero-by-AI/live-weights/issues) खोलें।
