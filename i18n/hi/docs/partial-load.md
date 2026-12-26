[English](../../../docs/partial-load.md) · [中文](../../zh/docs/partial-load.md) · **हिन्दी** · [Español](../../es/docs/partial-load.md) · [العربية](../../ar/docs/partial-load.md) · [Hrvatski](../../hr/docs/partial-load.md) · [Български](../../bg/docs/partial-load.md) · [Italiano](../../it/docs/partial-load.md) · [Deutsch](../../de/docs/partial-load.md)

# Partial load

**Partial load** टैब कैसे इस्तेमाल करें। वापस [README](../README.md) पर।

इस टैब में तीन blocks हैं। पहले दो के मुख्य functions के लिए patch किया हुआ इंजन चाहिए; तीसरे, **Skeleton**, के लिए नहीं। Skeleton एक sparse GGUF है।

> [!NOTE]
> Patch सिर्फ़ Qwen3.8-Flash-Next के साथ Gufo 0.37.0 के लिए है, यानी उसी मॉडल के लिए जिस पर यह टैब बना। Qwen4 के साथ हमने यह टैब अभी इस्तेमाल नहीं किया है।

असली इंजन पर, एक मशीन पर, यह चलाया गया है: VRAM और RAM वाला block (आठ लेयर बाहर ले जाने से 12.8 GiB VRAM खाली हुई, और हर माप में टेक्स्ट वही रहा), expert का इस्तेमाल record करना और उसका analysis (एक साथ दो बातचीत भी), और skeleton बनाना, जो पहले के एक अलग run वाले skeleton से हूबहू मिला; उस run में हर लेयर खींचने पर पूरे मॉडल वाले जवाब आए थे। टैब से खींचना और खाली करना अब तक सिर्फ़ tests में, एक नकली इंजन पर चला है।

**VRAM and RAM.** **Layers in VRAM** सेट करें और **Apply** पर क्लिक करें: आख़िरी लेयर RAM में जाती हैं, या वापस आती हैं, और मॉडल लोड रहता है। **Measure** एक तय सवाल से 200 token generate करता है और table में एक row जोड़ता है, जिसमें VRAM, खाली RAM, speed, और यह होता है कि टेक्स्ट उस मॉडल की पहली row जैसा ही है या नहीं। Measure ऐसे किसी भी इंजन के साथ चलता है जिस तक पैनल पहुँच सके; लेयर ले जाने के लिए Gufo 0.37.0 चाहिए, जो [`engine/gufo-residency`](../../../engine/gufo-residency) के patch के साथ build हुआ हो और `GUFO_RESIDENCY_DIR` के साथ चालू किया गया हो। टैब वह folder चलते हुए process से ढूँढ लेता है, इसलिए कुछ configure नहीं करना पड़ता। `GUFO_RESIDENCY_MOVABLE` तय करता है कि आख़िरी कितनी लेयर ले जाई जा सकती हैं। जो लेयर ले जाई जा सकती हैं, उनके weights पैनल को नहीं दिखते: टैब बताता है कि वे कितनी हैं, और जब तक यह control चालू है, दूसरे टैब उन्हें पढ़ या edit नहीं कर सकते।

अगर आप मेमोरी control के लिए **Turn on** / **Turn off** बटन चाहते हैं, तो `partial_load/motor.json` बनाएँ, जिसमें इंजन को इसके साथ और इसके बिना restart करने के आपके अपने commands हों:

```json
{
  "ligar": ["systemctl", "restart", "my-engine-residency"],
  "desligar": ["systemctl", "restart", "my-engine"],
  "aviso": "The model reloads and stops answering for a while."
}
```

`ligar` यानी चालू, `desligar` यानी बंद, और `aviso` वह टेक्स्ट है जो आपके confirm करने से पहले दिखता है। हर command arguments की एक सूची है, बिना shell के root के तौर पर चलता है, और restart शुरू होते ही उसे लौट आना चाहिए। यह फ़ाइल optional है।

**Expert use.** यह दिखाता है कि आप मॉडल से जो पूछते हैं, उसका ज़्यादातर काम कुछ ही expert करते हैं या नहीं। Record करने के लिए वही patch किया हुआ इंजन चाहिए।

1. **Record** पर क्लिक करें, मॉडल को हमेशा की तरह इस्तेमाल करें, फिर **Stop** पर। सिर्फ़ record करना हो तो इंजन को `GUFO_RESIDENCY_MOVABLE=0` के साथ चालू करें।
2. Recording को एक नाम दें और **Save** पर क्लिक करें। यह `partial_load/rastros/` में जाती है और इसका analysis तुरंत होता है। **Analyze** इसे दूसरे cache sizes के साथ फिर चलाता है, और patch किए हुए इंजन के बिना भी काम करता है।
3. नंबरों को उनके tag के हिसाब से पढ़ें:
   - **measured** (मापा हुआ): हर लेयर के सबसे ज़्यादा इस्तेमाल हुए expert कितना काम करते हैं, हर लेयर ने कितने अलग-अलग expert इस्तेमाल किए, और यही बात request के हिसाब से। "Chosen beforehand" requests के पहले आधे हिस्से पर expert चुनता है और दूसरे आधे पर उन्हें जाँचता है।
   - **estimated** (अनुमानित): एक simulation जो हर लेयर के सिर्फ़ N expert मेमोरी में रखता है और बाकी डिस्क से पढ़ता है। यह हर token पर misses, खाली हुई VRAM और हर token पर पढ़ने का समय देता है। असल में कुछ भी इधर से उधर नहीं जाता। पढ़ने के समय के लिए **Disk read per expert** भरें या **Measure the disk** पर क्लिक करें।

**Skeleton (sparse GGUF).** GGUF की एक copy जिसमें बड़े quantized tensor खाली छोड़े गए हैं: दिखने में उतना ही size, पर डिस्क पर बहुत कम जगह। इंजन इसे जल्दी लोड कर लेता है, और हर खाली tensor शून्य गिना जाता है, जब तक आप उसके weights अंदर न खींचें।

1. पूरा मॉडल चलता हुआ हो, तब **Create a skeleton** खोलें और **Find the ones the engine converts** पर क्लिक करें। कुछ इंजन लोड करते समय कुछ tensor convert करते हैं, इसलिए उनके मूल bytes कभी GPU पर नहीं होते और बाद में उन्हें भरने का कोई असर नहीं होगा। ऐसे tensor **Stay real** सूची में जाते हैं और पूरे copy होते हैं।
2. **Real model** और **Destination folder** भरें और **Create skeleton** पर क्लिक करें। इसमें सिर्फ़ डिस्क पढ़ी और लिखी जाती है। 1 MB या उससे बड़े quantized tensor खाली छोड़े जाते हैं; यह limit आप बदल सकते हैं। असली मॉडल को अपनी जगह रहने दें: खींचना और restore करना उसी से पढ़ते हैं।
3. अपना इंजन उसके सामान्य command से चालू करें, पर मॉडल की जगह skeleton फ़ाइल का path दें। पैनल यह आपके लिए नहीं करता। एक से ज़्यादा इंजन चल रहे हों, तो **Weight editor** के process selector में इसे चुनें।
4. **Pull everything** पर क्लिक करें, या लेयर और tensor type चुनकर **Pull** पर क्लिक करें। **Empty** इसका उल्टा करता है। Grid दिखाता है कि कौन-से हिस्से भरे हैं। जिस हिस्से को आपने edit किया था, उसे खींचने या खाली करने पर edit चला जाता है, और टैब पहले पूछता है।

सीमाएँ:

- किसी हिस्से को खाली करने से उसका काम बंद हो जाता है। इससे VRAM खाली नहीं होती: इंजन लोड होते समय पूरी जगह reserve कर लेता है।
- जिस tensor को इंजन ज़रूरत पड़ने पर फ़ाइल से पढ़ता है, वह skeleton फ़ाइल में ही भरा जाता है, इसलिए वह डिस्क पर जगह लेता है और reload के बाद भी भरा रहता है। GPU पर खींची गई हर चीज़ इंजन के reload होने पर फिर खाली हो जाती है।
- अगर कोई इंजन skeleton इस्तेमाल कर रहा हो और आप उसे दोबारा बनाएँ, तो खींचने से पहले उस इंजन को restart करें।
