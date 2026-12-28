[English](../../../docs/internals.md) · [中文](../../zh/docs/internals.md) · **हिन्दी** · [Español](../../es/docs/internals.md) · [العربية](../../ar/docs/internals.md) · [Hrvatski](../../hr/docs/internals.md) · [Български](../../bg/docs/internals.md) · [Italiano](../../it/docs/internals.md) · [Deutsch](../../de/docs/internals.md)

# यह कैसे काम करता है

वापस [documentation](README.md) पर।

## Weights को ढूँढना

1. सर्वर ऐसा चलता हुआ `gufo serve` या `llama-server` ढूँढता है जिसमें GPU मेमोरी mapped हो या, CPU पर, खुद GGUF फ़ाइल mapped हो, और उसकी command line से मॉडल का path पढ़ता है।
2. वह GGUF फ़ाइल का header पढ़ता है: हर tensor का नाम, type, shape और जगह।
3. वह `/proc/PID/maps` में दिख रहे GPU मेमोरी के हर block की शुरुआत को फ़ाइल के हर tensor की शुरुआत से मिलाता है। Match तभी माना जाता है जब शुरुआत, बीच और अंत, तीनों एक जैसे हों।
4. Address `/var/tmp/pesos_vivo/PID.json` में रखे जाते हैं, जब तक मॉडल reload न हो।

जिस tensor का match नहीं मिला, उसे न पढ़ा जा सकता है और न edit किया जा सकता है। ऐसा तब होता है जब इंजन उसे लोड करते समय convert करता है, CPU पर रखता है या दूसरे tensor के साथ मिलाकर store करता है। Gufo के साथ Qwen4-35B-A3B Q8_0 पर 882 में से 648 मिलते हैं: 34.4 GB, जिनमें expert, attention और state-space की matrices शामिल हैं।

`llama-server` के साथ खोज उन tensor तक भी जाती है जो किसी बड़े block के अंदर पैक हैं, और उन मॉडल तक भी जो फ़ाइल से सीधे CPU पर चल रहे हैं। इस आख़िरी मामले में मेमोरी ही फ़ाइल है, इसलिए edit करने से तब तक मना किया जाता है जब तक आप **Make editable** पर क्लिक न करें। वह उसकी जगह process के अंदर एक private copy रख देता है।

## एक नंबर बदलना

Weights compressed blocks में store होते हैं। एक value बदलने के लिए सर्वर block को पढ़ता है, उसे नंबरों में बदलता है, बदलाव लगाता है, उसी फ़ॉर्मैट में फिर compress करता है और `/proc/PID/mem` के ज़रिए लिख देता है। मॉडल जो अगला शब्द निकालता है, उसमें यह बदलाव लग चुका होता है।

Store हुई value आपकी माँगी हुई value से थोड़ी अलग हो सकती है, क्योंकि एक block में bits कम होते हैं। Editor दोनों दिखाता है। F32, F16, BF16 और Q8_0 सीधे लिखे जाते हैं; बाकी types के लिए `libggml-base.so` चाहिए।

## वापस पहले जैसा करना

मूल हमेशा GGUF फ़ाइल है। **Restore** उसके bytes को मेमोरी के ऊपर copy करता है। **Undo** हर operation से पहले के bytes सर्वर की अपनी मेमोरी में रखता है, इसलिए सर्वर restart होने पर वह चला जाता है। Restore नहीं जाता।

## Edit को अलग-अलग रखना

- **एक समय में एक job।** जो job weights पर लिखता है, या उनके साथ मापता है, वह अपनी पूरी अवधि के लिए reservation लेता है। कोई लाइन में इंतज़ार नहीं करता: दूसरे job को मना कर दिया जाता है।
- **हर row का एक मालिक है।** पैनल record करता है कि किस टैब ने कौन-सी rows edit कीं। कोई टैब दूसरे टैब की rows के ऊपर नहीं लिख सकता, और उसे बंद करने पर सिर्फ़ उसकी अपनी rows लौटती हैं।
- **Edit के दौरान मॉडल का पोर्ट बंद रहता है।** पहला write एक `iptables` rule जोड़ता है जो दूसरे local प्रोग्रामों को पोर्ट 8091 से रोकता है। सर्वर पहले चल रही requests के लिए 90 सेकंड तक रुकता है; अगर वे पूरी नहीं होतीं, तो कुछ नहीं लिखा जाता। पोर्ट तब फिर खुलता है जब हर weight फ़ाइल से मेल खाता है। सिर्फ़ root के अपने processes निकल पाते हैं, और यह rule सिर्फ़ local connections पर लागू है। यह सिर्फ़ पोर्ट 8091 के लिए है: इंजन किसी और पोर्ट पर हो, तो edit के दौरान भी दूसरे प्रोग्राम मॉडल तक पहुँच सकते हैं।

## सोचते हुए मॉडल को पढ़ना

| क्या | कैसे | कौन इस्तेमाल करता है |
|---|---|---|
| Router के चुने हुए expert | `gdb` हर लोड पर एक बार address ढूँढता है; फिर request के दौरान मेमोरी पढ़ी जाती है | Weight editor |
| हर लेयर के अंत की state | [`engine/layer-spy`](../../../engine/layer-spy/README.md), address उसी तरीक़े से ढूँढकर | Pulse, Activation trace, Trace comparison |
| मॉडल को रोकना और state बदलना | [इंजन में एक patch](../../../engine/gufo-debugger/README.md) | Debugger |

पहले दो तरीक़े इंजन को करीब एक सेकंड के लिए रोकते हैं, हर लोड पर एक बार।

## किसी edit को मापना

- **वही सवाल, पहले और बाद में,** temperature 0 और fixed seed के साथ।
- **एक random control:** वही बदलाव, पर random दिशा या random expert के साथ। अगर उससे भी वही होता है, तो वजह वह दिशा नहीं थी।
- **Held-out सवाल,** Validation और Agent sandbox में। ये edit बनाने में इस्तेमाल नहीं हुए, और एक ही बार चलते हैं।
- **Statistics:** paired जवाबों के लिए exact McNemar, कई tests के लिए Holm। फ़ैसला कोड करता है, मॉडल नहीं।

## Cage

Agent session `systemd-run` से एक temporary user के तौर पर चलता है: नेटवर्क नहीं, home folder नहीं और system read-only। एक socket एक gate तक जाता है, जो मॉडल को requests और पैनल के गिने-चुने operations आगे भेजता है। Gate edit गिनता है, hypothesis और पूर्वानुमान माँगता है, और सब कुछ `/var/lib/pesos-gaiola` में log करता है।

## चीज़ें कहाँ रखी जाती हैं

| जगह | क्या है |
|---|---|
| `/etc/pesos-vivo/pesos-dono.chave` | Owner key, जिसे root पढ़ सकता है |
| `/var/tmp/pesos_vivo/` | मॉडल के हर लोड के address और edit की सूची |
| `diario.jsonl` | Edit और माप का log |
| `edicoes/` | Weight editor में save किए गए edit |
| `exports/` | **Export to the GGUF** से बनी मॉडल की कॉपियाँ, हर एक अलग फ़ोल्डर में |
| `trace/nuvens/`, `trace/cache/` | Tensor के चित्र और दूसरी फ़ाइलें जिन्हें Trace टैब दोबारा बना सकते हैं |
| हर टैब का एक folder, जैसे `answer_edit/` या `pulse/` | उस टैब ने जो save किया |
| `/var/lib/pesos-gaiola/` | Agent sessions के log |

इस सूची में प्रोजेक्ट के अपने जितने folders हैं, वे सब `.gitignore` में हैं।
