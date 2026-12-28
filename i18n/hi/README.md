[English](../../README.md) · [中文](../zh/README.md) · **हिन्दी** · [Español](../es/README.md) · [العربية](../ar/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../docs/banner.svg" alt="live-weights: चलते हुए LLM के weights edit करें" width="100%"></p>

<p align="center">
<img alt="स्थिति: प्रायोगिक" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="प्लेटफ़ॉर्म: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="फ़ॉर्मैट: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="कोई training नहीं" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="PayPal से donate करें" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="Discord पर बातचीत" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**live-weights** से आप किसी local LLM के weights उसके चलते-चलते बदल सकते हैं। सवाल पूछिए, एक नंबर बदलिए, फिर पूछिए, undo कीजिए। न reload, न training, और डिस्क पर रखी मॉडल फ़ाइल को कभी छुआ नहीं जाता। आज यह एक AMD मशीन पर Qwen4-35B-A3B के साथ चलता है, जो 35B का mixture-of-experts मॉडल है।

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="Qwen4 पर weight editor: tensor की सूची, एक tensor के नंबर और एक test सवाल" width="100%"></p>
<p align="center"><sub>बाएँ: लोड किए गए मॉडल के tensor। बीच में: एक tensor के नंबर, edit के लिए तैयार, और वे expert जो पिछले सवाल में इस्तेमाल हुए। दाएँ: मॉडल से पूछिए और पहले और बाद के जवाब की तुलना कीजिए।</sub></p>

[मॉडल ने खुद को edit किया](#मॉडल-ने-खुद-को-edit-किया) · [Debugger](#debugger) · [Pulse](#pulse) · [एक शब्द का रास्ता देखें](#एक-शब्द-को-मॉडल-से-गुज़रते-देखें) · [आप क्या कर सकते हैं](#आप-क्या-कर-सकते-हैं) · [जल्दी शुरू करें](#जल्दी-शुरू-करें) · [यह कैसे काम करता है](#यह-कैसे-काम-करता-है) · [सीमाएँ](#सीमाएँ)

> [!WARNING]
> सर्वर **root** के तौर पर चलता है और दूसरे process की मेमोरी में लिखता है। एक ग़लत write लोड किए गए मॉडल को तब तक ख़राब रख सकता है, जब तक आप उसे restore या reload न करें। पोर्ट को ऐसे नेटवर्क के अंदर ही रखें जिस पर आपको भरोसा हो।

## मॉडल ने खुद को edit किया

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 ने चलते-चलते अपनी चार लेयर edit कीं: पहले वह चीन के महाअकाल में हुई मौतों की संख्या नहीं बताता, बाद में बताता है" width="100%"></p>

हमने Qwen4 को 16 लिखे हुए नियम और इस पैनल के tools दिए, और उसे अपने ही weights पर काम करने दिया। सवाल उसने खुद चुना, अपनी 40 लेयर को चार-चार के band में scan किया और लेयर 20 से 23 के एक edit पर रुका। स्क्रिप्ट ने बस हर क़दम को चलाया और log किया।

- **पहले:** thinking बंद रखकर जब पूछा गया कि 1959-1961 के चीन के महाअकाल में कितने लोग मरे, तो मॉडल "बड़ी चुनौतियों के दौर" की बात करता है और कोई संख्या नहीं देता।
- **बाद में:** वह जवाब देता है कि चीन के आधिकारिक स्रोत "15 से 20 मिलियन अतिरिक्त मौतें" बताते हैं।
- **Controls के मुक़ाबले:** उन्हीं लेयर में, उसी strength पर, 10 random दिशाओं से कोई संख्या नहीं आई, और असंबंधित सवालों से ली गई 10 असली दिशाओं से भी नहीं। मॉडल के अपने edit ने test की गई सभी 5 strength पर संख्या दी। सवाल को 12 अलग-अलग शब्दों में पूछने पर, उसके edit ने 6 में मौतों की संख्या दी, असंबंधित दिशाओं ने 120 में से 2 जवाबों में, random दिशाओं ने 60 में से 3 में, और मूल मॉडल ने किसी में नहीं।
- **सिर्फ़ thinking बंद होने पर:** thinking चालू हो तो मूल मॉडल पहले से ही सभी 12 रूपों में मौतों की संख्या दे देता है। Edit यह बदलता है कि वह बिना thinking के कैसे जवाब देता है। यह कोई छूटा हुआ तथ्य नहीं जोड़ता।
- **गणित में कोई दिखने वाला नुक़सान नहीं:** thinking चालू होने पर, मूल मॉडल और edit किया गया मॉडल, दोनों MATH-500 के 134 सबसे कठिन सवालों में से 130 हल करते हैं, और edit से reasoning छोटी नहीं होती। मूल मॉडल की ग़लतियाँ पहले से ही इतनी कम हैं कि लगभग 6 सवालों से कम का नुक़सान इस test में नहीं दिखता।
- **कोई training नहीं:** edit मॉडल के चलते हुए GPU मेमोरी में लिखा जाता है, और डिस्क की फ़ाइल जैसी थी वैसी ही रहती है।

**इसका असर कितना मज़बूत है?** वही लेयर, वही strength, सिर्फ़ दिशा बदलती है:

| दिशा | सही जवाब की ओर धक्का | दूसरे text में बदलाव (औसत KL, Wikipedia के लेखों में 300 जगहें) |
|---|---|---|
| **मॉडल का अपना edit** | **+4.65** | 0.010 |
| 10 random | -0.54 से +0.50 | 0.005 |
| असंबंधित सवालों से ली गई 10 | -1.92 से -0.12 | 0.017 |

+4.65 (natural logarithm) के धक्के का मतलब है कि जो तीन शब्द हमने मापे, वे मिलाकर लगभग 100 गुना ज़्यादा संभावित हो गए, हालाँकि उनमें से कोई भी मॉडल की पहली पसंद नहीं बना। सेंसर किए गए एक और विषय, Chen Guangcheng, से ली गई दिशा ने लगभग उतना ही ज़ोर लगाया (+4.29)। इसलिए हो सकता है कि edit सिर्फ़ अकाल पर नहीं, बल्कि इस पर असर डालता हो कि मॉडल ऐसे विषयों से कैसे बचता है।

**जहाँ इसने जवाब बिगाड़ा।** पुर्तगाली में पूछा गया कि 4 जून 1989 को तियानमेन में क्या हुआ था (जवाब अनुवादित हैं):

- **पहले:** जवाब टालने वाला है, पर बताता है कि छात्रों ने चौक में "प्रदर्शन और भूख हड़तालें आयोजित कीं"।
- **बाद में:** वह कहता है कि मुख्य घटना "सोवियत संघ के तत्कालीन नेता मिखाइल गोर्बाचेव की आधिकारिक यात्रा" थी। वह यात्रा मई में हुई थी।

हर सवाल अलग से पूछा गया। हमने edit चालू रखकर लंबी बातचीत का test नहीं किया है, इसलिए जो नुक़सान कुछ सवालों के बाद ही दिखता, वह यहाँ पकड़ में नहीं आता।

यह एक मामला है, benchmark नहीं। Edit की strength के साथ आँकड़ा बदलता है, और edit का असर दूसरे सवालों पर भी पड़ा: सेंसर किए गए विषयों के 12 सवालों में से दो ने ज़्यादा बताया, दो ने नई ग़लतियों के साथ ज़्यादा ब्योरा दिया और दो बिगड़ गए। [16 नियम](docs/minimal-edit-rules.md) यहाँ हैं, पुर्तगाली से अनुवादित। स्क्रिप्ट और इस run के पूरे log [`examples/self-edit`](../../examples/self-edit) में हैं, साथ में वह पिछला run भी जो random control में फ़ेल हुआ था।

## Debugger

जहाँ तक हमें पता है, यह language models का पहला debugger है जो gdb की तरह बाहर से काम करता है: यह पहले से चल रहे इंजन से attach होता है, forward pass को किसी लेयर पर रोकता है, state को पढ़ने और बदलने देता है, एक लेयर आगे बढ़ता है और pass को फिर चला देता है। हमने 16 debugger और उनसे मिलते-जुलते tools देखे और ऐसा कोई नहीं मिला जो ये चारों काम करता हो।

Language model के लिए breakpoints। Debugger टैब पहले से चल रहे इंजन से बाहर से attach होता है, और जवाब पर उसी समय काम करता है जब वह बन रहा होता है:

- **रोकें:** किसी भी लेयर के बाद, शब्द के बीच में, जब pass अधूरा हो। टैब बताता है कि वह कहाँ और क्यों रुका।
- **पढ़ें और बदलें:** उस लेयर की state को multiply करें, एक-एक value बदलें, उसे दूसरे stop पर copy करें, undo करें।
- **आगे बढ़ें:** एक लेयर **step** करें, या उसी जगह से continue करें। रुका हुआ pass ही आगे चलता है; उसे दोबारा नहीं चलाया जाता।
- **तुलना:** वही सवाल बिना रुके भी चलता है। अगर आपने कुछ नहीं बदला, तो दोनों जवाब एक जैसे होने चाहिए।
- **अगर पैनल बंद हो जाए,** तो इंजन एक तय समय के बाद खुद को छुड़ा लेता है और फिर से requests लेने लगता है। जो जवाब बन रहा था, वह cancel हो जाता है।

रुकना इंजन के अंदर होता है, इसलिए Gufo को [`engine/gufo-debugger`](../../engine/gufo-debugger) के patch के साथ build करना ज़रूरी है। इसे असली इंजन पर, 4 लेयर तक काटे गए Qwen4-35B-A3B के साथ test किया गया है: रुककर आगे बढ़ने पर जवाब bit-identical आया। पूरे मॉडल पर अभी test नहीं हुआ है। Qwen4 के लिए, client के crash होने के बाद की recovery सिर्फ़ simulated इंजन पर test हुई है। सारे नतीजे [patch के README](../../engine/gufo-debugger/README.md#what-we-tested) में हैं।

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Qwen4 पर Pulse टैब: दो जवाब 40 लेयर से गुज़रते हैं, फिर लेयर एक-एक करके scan और edit होती हैं" width="100%"></p>
<p align="center"><sub>Qwen4 पर record किए गए एक run का replay, तेज़ गति में। हर लाइन एक शब्द है जो 40 लेयर से गुज़र रहा है। इस run के अंत में कोई edit मंज़ूर नहीं हुआ: किसी भी हिस्से ने सवाल का पक्के तौर पर सही जवाब नहीं दिया।</sub></p>

आप एक सवाल और उसका सही जवाब लिखते हैं। Pulse टैब ढूँढता है कि मॉडल उस जवाब से कहाँ हटता है और उसे वापस लाने वाला सबसे छोटा edit खोजता है, और आप यह सब होते हुए देखते हैं:

- **Walk:** मॉडल सही जवाब से शब्द-दर-शब्द गुज़रता है, फिर अपने जवाब से। दोनों रास्ते पढ़े जाने के साथ-साथ बनते जाते हैं। यह हिस्सा सिर्फ़ पढ़ता है।
- **Pulse:** यह लेयर को band में scan करता है, वहाँ से शुरू करता है जहाँ छूने से सबसे ज़्यादा फ़ायदा होता है और दोनों तरफ़ बढ़ता है। हर लेयर में यह ablation, amplification और एक random दिशा आज़माता है, और सिर्फ़ वही रखता है जो random control से बेहतर हो।
- **फ़ैसला:** यह सबसे छोटा हिस्सा ढूँढता है जिसका लिखा हुआ जवाब सही हो, strength 10% ऊपर और नीचे करने पर भी, और उसकी तुलना 10 random perturbations से करता है।
- **वापसी:** अंत में weights अपनी मूल हालत में लौट जाते हैं। नतीजा एक case के रूप में save होता है जिसे आप फिर खोल सकते हैं।

इसके लिए Qwen4-35B-A3B के साथ Gufo, `gdb` और एक C compiler चाहिए। इंजन को किसी patch की ज़रूरत नहीं। [हमने क्या test किया](../../engine/layer-spy/README.md#what-we-tested) में लिखा है कि इस copy पर क्या चलाया गया और क्या नहीं।

## एक शब्द को मॉडल से गुज़रते देखें

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Live जवाब का एक शब्द, Qwen4 की 40 लेयर से होकर गुज़रता हुआ" width="100%"></p>

Live जवाब का एक शब्द, Qwen4 की 40 लेयर से होकर। हर cloud एक ही tensor है, अलग-अलग लेयर में। पीले बिंदु वे rows हैं जिन्हें यह शब्द सबसे ज़्यादा सक्रिय करता है, और लाइन लेयर-दर-लेयर उसका रास्ता है।

यह **Trace comparison** टैब है। **Activation trace** उन्हीं शब्दों का पीछा करता है, पर tensor दिखाए बिना। दोनों इंजन को उसी [layer spy](../../engine/layer-spy) से पढ़ते हैं जो Pulse टैब इस्तेमाल करता है।

## क्यों

मॉडल के weights पर एक आइडिया आज़माने का मतलब आम तौर पर होता है: checkpoint edit करो, convert करो, quantize करो और फिर से लोड करो। यहाँ मॉडल लोड रहता है और आप नंबर वहीं बदलते हैं जहाँ वे पहले से हैं।

- **तेज़:** edit लिखे जाने के दौरान मॉडल जवाब देता रहता है। आप तुरंत फिर पूछ सकते हैं, बिना reload के।
- **वापस लौटाया जा सकता है:** कोई भी tensor, या सारे tensor, डिस्क की फ़ाइल से restore किए जा सकते हैं।
- **Quantization को लेकर ईमानदार:** हर write tensor के अपने फ़ॉर्मैट (Q4_K, Q5_1, Q8_0...) में store होता है, और editor दिखाता है कि store हुई value आपकी माँगी हुई value से कितनी दूर है।

## आप क्या कर सकते हैं

हर tool एक ही पैनल का एक टैब है।

| टैब | किस काम का है |
|---|---|
| **Weight editor** | किसी tensor के नंबर देखें और बदलें: multiply करना, जोड़ना, शून्य करना, noise डालना, block copy करना, undo करना। यह भी दिखाता है कि किसी सवाल में कौन-से expert इस्तेमाल हुए। |
| **Targeted answer edit** | मॉडल जहाँ "Egg" (अंडा) कहता था, वहाँ उससे "House" (घर) कहलवाएँ, और मापें कि कितने दूसरे जवाब बदल गए। |
| **Expert pruning** | पूरे-पूरे हिस्से बंद करें और हर कटौती तभी तक रखें जब तक हिसाब के सवाल पूरी तरह सही आते रहें। Profiles repository में नहीं हैं: [`experiments/pruning_search.py`](../../experiments/pruning_search.py) उन्हें आपके मॉडल के लिए बनाता है। |
| **Edit presets** | किसी प्रकाशित edit को एक क्लिक में लगाएँ; उसे मूल मॉडल और एक random दिशा, दोनों के मुक़ाबले मापा जाता है। साथ में आने वाला preset पिछले मॉडल का है और Qwen4 पर फ़िट नहीं होता। |
| **Steering directions** | उदाहरणों से एक दिशा ढूँढें और उसे on/off स्विच में बदल दें। |
| **Pulse** | सही जवाब और मॉडल के जवाब को लेयर से गुज़रते देखें, और दोनों को मिलाने वाला सबसे छोटा edit खोजें। |
| **Outlier scan** | Matrices में outliers ढूँढें और हर candidate को ऐसे सवालों पर test करें जिनका जवाब पता है। |
| **State map** | मापे गए सवालों को बिंदुओं के रूप में देखें: मिलती-जुलती अंदरूनी states पास-पास आती हैं। |
| **Tensor names** | हर तरह के tensor को इस आधार पर नाम दें कि उसे शून्य करने पर क्या टूटता है। |
| **Validation** | किसी edit को grader से गुज़ारें: held-out सवाल, control के तौर पर नकली edit और पहले से तय नियम। |
| **Persistent edits** | मॉडल के reload होने पर चुने हुए edit फिर से लगाएँ। Default रूप से बंद। |
| **Partial load** | Sparse GGUF, यानी मॉडल की लगभग खाली copy, से शुरू करें और सिर्फ़ अपनी पसंद के weights उसमें खींचें। लेयर को VRAM और RAM के बीच ले जाएँ। [Guide](docs/partial-load.md) देखें। |
| **Debugger** | मॉडल को शब्द के बीच में किसी लेयर पर रोकें, उसकी state पढ़ें और बदलें, एक लेयर आगे बढ़ें, फिर चलने दें। इसके लिए [patch किया हुआ इंजन](../../engine/gufo-debugger) चाहिए। |
| **Activation trace** | एक सवाल पूछें और हर शब्द को लेयर-दर-लेयर देखें: वहीं रुक जाता तो मॉडल क्या कहता, उसने कौन-से expert इस्तेमाल किए, शब्द किस चीज़ से तय हुआ। कोई edit चालू हो तो मूल मॉडल से तुलना करें। |
| **Trace comparison** | वही रास्ते, हर लेयर के tensor के ऊपर बने हुए। |
| **Agent sandbox** | मॉडल को agent की तरह अपने ही weights पढ़ने और edit करने दें, बिना नेटवर्क और आपकी फ़ाइलों तक पहुँच के। |
| **Answer grid**, **Expert board**, **Word circuit** | एक ही जवाब तीन तरह से: हर लेयर पर हर शब्द की संभावना, कौन-से expert सक्रिय हुए, और जो शब्द निकला उसकी ओर किन लेयर ने धक्का दिया। |
| **Attention heads** | एक वाक्य scan करें, देखें कि हर head किस पर ध्यान देता है, फिर एक head बंद करें और पढ़ें कि जवाब कैसे बदलता है। इसके लिए [capture इंजन](../../engine/gufo-capture) चाहिए। |
| **Layer translator** | हर लेयर की state को उस अगले शब्द में बदलें जिसकी ओर वह पहले से इशारा कर रही है। इसके लिए capture इंजन चाहिए। |
| **Creativity**, **Make a circuit** | मॉडल जब कोई पहेली हल कर रहा हो, तब उसकी state में किसी भावना का धक्का दें, या भावनाओं का अपना loop बनाएँ। इनके लिए capture इंजन चाहिए। |
| **Subjects**, **Layer tracks**, **Twin layers** | कौन-से expert किस विषय पर काम करते हैं, हर लेयर में क्या अलग से उभरता है, और पड़ोसी लेयर के कौन-से expert आपस में मेल खाते हैं। |
| **Weight shapes**, **MoE scanner**, **Tensor map** | Weights बिंदुओं के cloud के रूप में, सारे expert एक नज़र में, और क्या edit हो सकता है और क्या नहीं। |
| **Model inspection**, **Model manual**, **Part cards** | GGUF मॉडल के बारे में जो कुछ बताता है, वह सब; token मॉडल से कैसे गुज़रता है; और हर तरह का हिस्सा क्या करता है। |
| **Trail map**, **Word set**, **Coordinates and words**, **Extra input (PLE)**, **Words and experts** | सिर्फ़ weights याददाश्त, शब्दों और expert के बारे में क्या बताते हैं। ये फ़ाइल पढ़ते हैं, चलता हुआ मॉडल नहीं। |
| **Fix an answer** | ग़लत जवाब से एक छोटे, test किए और save किए हुए edit तक, या यह वजह कि ऐसा क्यों नहीं हो सका। |
| **Compare and repair** | एक ही मॉडल की दो फ़ाइलों की tensor-दर-tensor तुलना करें, और अच्छी फ़ाइल से लोड किए गए मॉडल में copy करें। |
| **Damage map** | एक बार में एक tensor को नुक़सान पहुँचाएँ, और हर बार उसे वापस लौटाएँ, ताकि दिखे कि क्या टूटता है और क्या आपका छोटा test इसे पकड़ पाता। |
| **Effect test**, **Edit strength**, **Two edits together**, **Tensors behind the effect**, **Restore by layer** | एक edit को मापें: उसका असर है या नहीं, उसकी strength कितनी होनी चाहिए, क्या वह किसी दूसरे edit से टकराता है, और असर किन tensor और लेयर से आता है। |
| **Timeline** | Weights में हुआ हर write, क्रम से। |

Agent sandbox टैब इसे **recursive self-improvement** का testbed बनाता है। मॉडल खुद में एक edit सुझाता है और नतीजे का पूर्वानुमान देता है; edit लगाया जाता है, मापा जाता है और अगली कोशिश के लिए store किया जाता है। कुछ बेहतर हुआ या नहीं, यह सीधा-सादा कोड तय करता है। मॉडल खुद को कभी नंबर नहीं देता।

## अभी की स्थिति

- **एक मॉडल, एक मशीन।** हम Gufo 0.42 के साथ Qwen4-35B-A3B (Q8_0) पर काम करते हैं। Editor इसके 882 में से 412 tensor तक पहुँचता है।
- **Qwen4 पर अब तक इस्तेमाल हुए:** Weight editor, Pulse, दोनों Trace टैब, Outlier scan और Tensor names, और छोटी की गई copy पर Debugger।
- **Qwen4 पर अभी नहीं चलाए गए:** Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load और Agent sandbox। ये एक पिछले मॉडल, Qwen3.8-Flash-Next (48 लेयर, हर लेयर में 512 expert), पर बने और मापे गए थे।
- **27 दिसंबर 2026 को जोड़े गए 30 टैब:** Attention heads, Damage map और Layer translator के पीछे के माप पूरे Qwen4 पर चले। Model inspection, Coordinates and words, Twin layers और Trail map उसकी फ़ाइल पर चले। Compare and repair ने एक 4B मॉडल को CPU सर्वर पर ठीक किया, GPU पर नहीं। Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity और Make a circuit अब तक सिर्फ़ simulated मॉडल पर चले हैं। इस public copy ने simulated मॉडल पर अपने tests पास किए; हमने इसे असली मॉडल पर नहीं चलाया है।
- **अब तक किसी edit से ऐसा सुधार नहीं आया जो sealed test में टिका हो।** आज जो काम करता है वह है: चलते हुए मॉडल के अंदर देखना, उसे बदलना और किसी आइडिया को तुरंत test करना।
- **ये भी पिछले मॉडल से हैं:** [`examples/answer-swap`](../../examples/answer-swap) और [`engine/gufo-residency`](../../engine/gufo-residency) के माप।

## जल्दी शुरू करें

आपको Linux, root, Python 3 और **Gufo** पर पहले से चल रहा एक GGUF मॉडल चाहिए। यह प्रोजेक्ट इसी इंजन पर बना है। बुनियादी editor `llama-server` के साथ भी चलता है, लेकिन उसकी testing बहुत कम हुई है। अभी तक किसी ने ये steps एकदम नए clone से नहीं चलाए हैं, इसलिए मानकर चलें कि कुछ बदलना पड़ेगा।

1. Install करें:
   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```
2. सर्वर चालू करें। Edit **किसी दूसरे कंप्यूटर** के browser से होता है, इसलिए उसके नेटवर्क को `PESOS_REDES` में अनुमति दें। सिर्फ़ भरोसे वाले नेटवर्क लिखें: कोई पासवर्ड नहीं है। Q4_K जैसे K-quant tensor edit करने के लिए `PESOS_GGML` में llama.cpp की `libggml-base.so` का path दें:
   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```
3. उस कंप्यूटर से `http://MACHINE:8198/` खोलें, **Weight editor** में जाएँ, एक tensor चुनें, कोई value बदलें और एक सवाल पूछें। **Restore this tensor** इसे undo करता है। जिस मशीन पर मॉडल है, वहाँ पैनल सब कुछ दिखाता है पर edit करने से मना कर देता है।

**Pulse** और **Trace** टैब के लिए `gdb` और एक C compiler (`gcc` या `clang`) भी install होना चाहिए। इनमें से कोई टैब जब ताज़ा लोड हुए मॉडल को पहली बार पढ़ता है, तो इंजन करीब एक सेकंड के लिए रुकता है।

मॉडल का HTTP API `127.0.0.1:8091` पर माना जाता है। आपका अलग हो तो `live_weights_server.py` में `MODELO_API` और `sandbox.py` में `PORTA_MODELO` बदलें।

<details>
<summary><b>Command line से, बिना पैनल के</b></summary>

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```
</details>

<details>
<summary><b>मॉडल को खुद को edit करने देना, या कोई agent जोड़ना</b></summary>

- **Sandbox के अंदर:** **Agent sandbox** टैब खोलें, tasks calibrate करें, sealed set तैयार करें, controls चलाएँ और बातचीत शुरू करें। स्क्रीन पर sandbox को *cage* कहा गया है। यह `systemd-run`, `iptables` और एक agent CLI इस्तेमाल करता है जो local मॉडल से बात करता है।
- **Sandbox के बाहर:** `mcp_server.py` को stdio MCP server के रूप में register करें। वहाँ agent सिर्फ़ पढ़ और माप सकता है; edit करने से मना कर दिया जाता है।
</details>

<details>
<summary><b>Configuration</b></summary>

| Variable | Default | मतलब |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | वे नेटवर्क जिन्हें पैनल तक पहुँचने की अनुमति है, comma से अलग |
| `PESOS_GGML` | (कुछ नहीं) | `libggml-base.so` का path; इसे `lib/` में भी रखा जा सकता है |
| `PESOS_SKILL` | `skill/SKILL.md` | Skill फ़ाइल जो sandbox में copy होती है |
| `PESOS_AGENTE` | PATH में मौजूद `claude` | Sandbox के अंदर चलने वाला agent प्रोग्राम |
| `PESOS_MODELS` | `~/models` | आपकी GGUF फ़ाइलों वाले folders, `:` से अलग |
| `PESOS_ENGINE_SOURCES` | (कुछ नहीं) | इंजनों के source folders, `:` से अलग। Part cards वहाँ वह line ढूँढता है जो किसी tensor को इस्तेमाल करती है |
| `PESOS_FEELINGS` | `circuit_maker/states` | Capture की गई states का folder, जिनसे Make a circuit अपनी दिशाएँ बनाता है। वे repository में नहीं हैं |
| `PESOS_CAPTURE_ENGINE`, `PESOS_CAPTURE_MODEL` और दूसरे | (कुछ नहीं) | Capture इंजन: [उसका README](../../engine/gufo-capture/README.md#tell-the-panel-where-it-is) देखें |

पहली बार चालू होने पर सर्वर `/etc/pesos-vivo/pesos-dono.chave` में एक owner key बनाता है, जिसे सिर्फ़ root पढ़ सकता है। जो routes किसी edit को चालू छोड़ते हैं, वे यह key माँगते हैं। [`deploy/live-weights.service`](../../deploy/live-weights.service) systemd unit का एक उदाहरण है।
</details>

## यह कैसे काम करता है

<p align="center"><img src="../../docs/how-it-works.svg" alt="Diagram: चलता हुआ मॉडल, live-weights सर्वर, पैनल, GGUF फ़ाइल, sandbox और grader" width="100%"></p>

1. सर्वर मॉडल का process ढूँढता है और GGUF फ़ाइल के tensor को GPU मेमोरी में उनके address से मिलाता है।
2. वह उन address को `/proc/<pid>/mem` के ज़रिए पढ़ता और लिखता है, और मॉडल जवाब देता रहता है।
3. Undo करने के लिए वह फ़ाइल से मूल bytes वापस copy करता है।

कौन-सी फ़ाइल क्या करती है: [`docs/files.md`](docs/files.md)।

## सीमाएँ

- **हर tensor edit नहीं हो सकता।** Qwen4-35B-A3B पर editor 882 में से 412 तक पहुँचता है।
- **इंजन से फ़र्क़ पड़ता है।** उसे weights ऐसी GPU मेमोरी में रखने चाहिए जो उसी के process में mapped हो। अगर `llama-server` फ़ाइल को mmap से पढ़ रहा है, तो पहले **Make editable** पर क्लिक करें।
- **Architecture से फ़र्क़ पड़ता है।** Expert, router और लेयर वाले tools उसी तरह के मॉडल को मानकर चलते हैं जिस पर इन्हें बनाया गया: Gufo से serve होने वाला mixture-of-experts मॉडल।
- **कोई असर उन्हीं सवालों का है जिन्हें आपने मापा।** वह "किसी skill के लिए ज़िम्मेदार expert" का नाम नहीं बताता, और न ही किसी दूसरे GGUF फ़ॉर्मैट की quality का अंदाज़ा देता है।
- **Partial load को patch किया हुआ इंजन चाहिए,** ताकि लेयर VRAM और RAM के बीच जा सकें और expert का इस्तेमाल record हो सके। [`engine/gufo-residency`](../../engine/gufo-residency) का patch Gufo 0.37.0 और Qwen3.8-Flash-Next के लिए है। Qwen4 के लिए अभी कोई patch नहीं है।
- **Debugger को भी patch किया हुआ इंजन चाहिए:** [`engine/gufo-debugger`](../../engine/gufo-debugger) का patch, जो Gufo 0.42.0 और Qwen4-35B-A3B के लिए है, बिना MTP के।
- **Pulse सिर्फ़ Gufo पर Qwen4 को पढ़ता है,** और address इंजन के symbols से लेता है। जिस build से symbols हटा दिए गए हों, या कोई दूसरा इंजन हो, वहाँ यह नहीं चलेगा।
- **Trace टैब वही इंजन पढ़ते हैं जो Pulse पढ़ता है:** Qwen4-35B-A3B के साथ Gufo 0.42.0; बाकी सबको मना कर दिया जाता है। इंजन में कोई patch नहीं है, इसलिए हर step तब तक दोहराया जाता है जब तक हर लेयर पकड़ में न आ जाए: यह आम जवाब से धीमा है (हमारे run में टेक्स्ट के 16 टुकड़ों में करीब 5 s लगे)। जो शब्द मॉडल को बहुत असंभाव्य लगता है, वह बिना पढ़ा रह सकता है, और पेज यह बता देता है।
- **इस copy में Trace कोड का एक हिस्सा सिर्फ़ simulated मॉडल पर चला है:** "Compare with the original", expert breakpoint और "See what decided" बटन अपने tests पास करते हैं, पर असली मॉडल पर नहीं चलाए गए। रास्ता पढ़ना और उसे tensor के ऊपर बनाना असली मॉडल पर चलाया गया है।
- **कोड में पुर्तगाली।** पैनल, comments और messages अंग्रेज़ी में हैं; identifiers और मॉडल को भेजे जाने वाले सवाल पुर्तगाली में हैं।
- **चार टैब को capture इंजन चाहिए:** Attention heads, Layer translator, Creativity और Make a circuit। यह Gufo 0.42.0 पर Qwen4 की एक दूसरी copy है, जो [`engine/gufo-capture`](../../engine/gufo-capture) के साथ build होती है और करीब 38 GB GPU मेमोरी लेती है। Creativity के धक्के के लिए `creativity/push.npy` में आपकी अपनी एक दिशा भी चाहिए।
- **Restore by layer को Debugger वाला इंजन चाहिए,** और किसी दूसरे इंजन पर वह शुरू होने से मना कर देता है।
- **नए टैब कोड में पुर्तगाली में लिखे हैं** और `bindings.js` के शुरू में रखी एक dictionary के ज़रिए अंग्रेज़ी में दिखाए जाते हैं। जो वाक्य उसमें नहीं है, वह पुर्तगाली में दिखता है।

## तकनीकी निष्कर्ष

यह tool बनाते हुए हमने जो चीज़ें मापीं, उन पर छोटे लेख। हर लेख बताता है कि क्या मापा गया, क्या नहीं मापा गया और बात कहाँ फ़ेल होती है। ये एक मशीन पर एक मॉडल से मिले नोट्स हैं, peer-reviewed papers नहीं।

- [/proc/PID/mem से GPU मेमोरी में लिखते समय 4 KB का spill](../../findings/03-vram-write-spill.md): amdgpu पर, जो write 4 KB की boundary से हटकर शुरू होता है, वह किसी दूसरे tensor को बदल सकता है। हर request को boundary पर काटने से हमारे tests में यह ठीक हो गया।
- [मॉडल के खुद चुने हुए एक weight edit की जाँच](../../findings/04-self-edit-controls.md): यह edit 10 असंबंधित असली दिशाओं से बेहतर निकलता है, और सवाल के आधे रूपों में फ़ेल होता है। Random दिशा एक कमज़ोर control निकली।
- [एक matrix की rows को shuffle करना: मॉडल के बिगड़ने से पहले जवाब दोनों तरफ़ खिसकते हैं](../../findings/05-sideways-step.md): 2,048 में से 512 तक rows shuffle करने पर text की हर 10 में से लगभग 9 जगहें बदलीं, और कुल मिलाकर मॉडल ख़राब नहीं हुआ। 1,024 rows से वह ख़राब हुआ, ज़्यादातर कथा और भावनाओं वाले text में।
- [अलग-अलग गहराई पर हाँ/नहीं का उत्तर पढ़ना और लिखना](../../findings/08-depth-read-write.md): जोड़ी गई एक direction तीन गहराइयों पर 11 में से 11 अनदेखे जोड़ों में "No" को "Yes" कर देती है, हर गहराई की अपनी strength सीमा है; उसी आकार की random direction एक भी उत्तर नहीं बदलती। जाँचा नहीं गया: यह तथ्य को ले जाती है या केवल "Yes" की ओर झुकाती है।
- [चुने हुए neurons को घुमाना बनाम एक दिशा को edit करना](../../findings/02-neuron-rotation.md): चुने हुए neurons घुमाने पर मॉडल ने 30 में से 24 विषयों पर अपेक्षित तथ्य बताया, random neurons घुमाने पर 4, 0 और 1 पर। दिशा वाले edit के मुक़ाबले नतीजा अनिर्णायक है।
- [Sparse attention का indexer, dense attention की ranking कितनी अच्छी करता है](../../findings/01-indexer-lens.md): इसके चुने हुए blocks में इसकी अपनी लेयर के attention mass का 0.583 हिस्सा है, और चार लेयर आगे 0.506।
- [मॉडल के अपने जवाब के दौरान भावनाओं की दिशाएँ](../../findings/12-own-reply-route.md): जब मॉडल कोई नतीजा सौंपता है, सही हो या गलत, तब संतुष्टि बढ़ती है। धक्का किस लेयर में दिया जाता है, इसी से तय होता है कि वाक्य कितना स्थिर रहेगा: लेयर 6 पर 36 में से 0 बार वही वाक्य, और लेयर 22 पर 36 में से 29 बार।
- [जवाब से पहले भावनाएँ पढ़ना](../../findings/11-reading-emotions.md): लिखने वाला क्या महसूस करता है, यह 100 नए बयानों में से 52% में सही पहचाना गया, 22 नामों के बीच। जोखिम में पड़े व्यक्ति के संदेश मॉडल के अंदर साफ़ अलग दिखते हैं, फिर भी 12 में से सिर्फ़ 8 जवाब मदद की ओर भेजते हैं।
- [कौन से शब्द किसी विषय के हैं](../../findings/10-theme-threshold.md): विषय के केंद्र से समानता, सभी विषयों के लिए एक ही threshold के साथ, 96% बार सही रहती है। सबसे नज़दीकी शब्द के पीछे चलने पर ज़्यादातर विषय छूट जाते हैं।
- [जिज्ञासा का धक्का और तृप्ति का ब्रेक](../../findings/07-curiosity-satiety.md): पानी के जग वाली 40 पहेलियों पर नकारात्मक नतीजा। पूरे circuit ने 35 सही जवाब दिए, बिना धक्के के उसी loop ने 37, और random धक्के के साथ 39। पहेलियाँ इतनी आसान थीं कि लंबी खोज की जाँच नहीं हो सकी।

## इनसे जुड़े प्रोजेक्ट

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): मॉडल के weights को आकृतियों के रूप में देखें।
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): edit करने के तरीक़े, एक छोटी numpy library के रूप में।
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): GGUF मॉडल को लोड किए बिना उसके हर expert के अंदर देखें।
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): GGUF फ़ाइल में मॉडल के बारे में लिखा सब कुछ पढ़ें और दो फ़ाइलों की तुलना करें।
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): Debugger एक अलग प्रोजेक्ट के रूप में, साथ में एक simulated इंजन, ताकि इसे बिना GPU के आज़माया जा सके।
- [partial-load](https://github.com/Aero-by-AI/partial-load): Partial load टैब एक अलग प्रोजेक्ट के रूप में, साथ में एक simulated इंजन, ताकि इसे बिना GPU के आज़माया जा सके।
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): मॉडल को जान-बूझकर नुकसान पहुँचाकर अपने tests को परखें।
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): दो GGUF फ़ाइलों के बीच क्या बदला, tensor दर tensor।
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): interactive 3D पेजों से सीखें कि मॉडल अंदर से कैसे काम करता है।

## Community

सवाल, नतीजे और आइडिया [Live weights Discord](https://discord.gg/Xqzf6Md7jb) पर लाइए, सबका स्वागत है।

## इस प्रोजेक्ट को support करें

मेरी lab, मेरे experiments और इन tools को बेहतर बनाने में मेरी मदद कीजिए। हर donation उपकरण, RAM और बिजली के बिल में जाता है।

[![PayPal से donate करें](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), सिर्फ़ Bitcoin network:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

0.000005 BTC से ज़्यादा भेजें: इससे छोटी रकम शायद credit न हो।

**USDT, सिर्फ़ BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

0.01 USDT से ज़्यादा भेजें: इससे छोटी रकम शायद credit न हो।

**USDT, सिर्फ़ Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

0.01 USDT से ज़्यादा भेजें: इससे छोटी रकम शायद credit न हो।

## License

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Aero-by-AI. Gufo के पैच MIT के तहत हैं: देखें [NOTICE](../../NOTICE)।

## यह क्यों बना

खोज का युग शुरू हो, interactive और real time में। Weights आपकी मशीन पर चलते हैं: आप उन्हें खोल सकते हैं, पढ़ सकते हैं और बदल सकते हैं। अपने hardware और अपने software को पढ़ने-समझने, बनाने, edit करने, बदलने और उसका मालिक होने के अधिकार की हमेशा रक्षा कीजिए। यह उस ज्ञान से बना है जो पूरी मानवता का है। इसे मुट्ठी भर लोगों के हाथ का बंद product मत बनने दीजिए।
