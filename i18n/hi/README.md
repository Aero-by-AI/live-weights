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

**live-weights** से आप किसी local LLM के weights उसके चलते-चलते बदल सकते हैं। सवाल पूछिए, एक नंबर बदलिए, फिर पूछिए, undo कीजिए। न reload, न training, और डिस्क पर रखी मॉडल फ़ाइल तभी बदलती है जब आप उसमें कोई edit export करें। आज यह एक AMD मशीन पर Qwen4-35B-A3B के साथ चलता है, जो 35B का mixture-of-experts मॉडल है। Weight editor दो इंजनों के साथ चलता है: **Gufo** और **llama.cpp** (`llama-server`)।

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="पैनल, जिसमें Qwen4 पर weight editor खुला है" width="100%"></p>
<p align="center"><sub>Qwen4 पर पैनल। बाएँ: सारे tools, काम के चरण के हिसाब से समूहों में। बीच में: tensor और उनमें से एक के नंबर, edit के लिए तैयार। दाएँ: मॉडल से पूछिए और पहले और बाद के जवाब की तुलना कीजिए।</sub></p>

<p align="center"><img src="../../docs/architecture.svg" alt="आर्किटेक्चर: ब्राउज़र, MCP से जुड़ा AI और sandbox में चलता agent सर्वर तक पहुँचते हैं; सर्वर चलते हुए मॉडल से सवाल पूछता है और उसकी मेमोरी में weights लिखता है; हर restore GGUF फ़ाइल से होता है" width="100%"></p>

[आप क्या कर सकते हैं](#आप-क्या-कर-सकते-हैं) · [Debugger](#debugger) · [Pulse](#pulse) · [एक शब्द का रास्ता देखें](#एक-शब्द-को-मॉडल-से-गुज़रते-देखें) · [मॉडल ने खुद को edit किया](#मॉडल-ने-खुद-को-edit-किया) · [जल्दी शुरू करें](#जल्दी-शुरू-करें) · [अभी की स्थिति](#अभी-की-स्थिति) · [निष्कर्ष](#तकनीकी-निष्कर्ष)

> [!WARNING]
> सर्वर **root** के तौर पर चलता है और दूसरे process की मेमोरी में लिखता है। एक ग़लत write लोड किए गए मॉडल को तब तक ख़राब रख सकता है, जब तक आप उसे restore या reload न करें। पोर्ट को ऐसे नेटवर्क के अंदर ही रखें जिस पर आपको भरोसा हो।

<a id="about-the-method"></a>

## विधि के बारे में: अन्वेषणात्मक प्रयोग

इस repository के अध्ययन और परीक्षण *अन्वेषणात्मक प्रयोग* (exploratory experimentation) से किए जाते हैं: वे तैयार सिद्धांत से नहीं, एक शुरुआती अवधारणा से शुरू होते हैं और प्रयोग जो दिखाते हैं उसी के पीछे चलते हैं। जिस manual में पहले से लिखा हो कि रास्ता कैसा है और कैसे काम करता है, उससे किसी बिल्कुल नई जगह नहीं पहुँचा जा सकता।

इसलिए वैज्ञानिक हिस्सों के बीच आपको कल्पनाशील नाम और उपमाएँ मिलेंगी, कभी-कभी ऐसी चीज़ों के लिए भी जिनका तकनीकी नाम पहले से है। यहाँ, उदाहरण के लिए, *skeleton* (ढाँचा) एक sparse GGUF है, *cage* (पिंजरा) एक sandbox है, और *layer twins* (जुड़वाँ) अलग-अलग layers के वे experts हैं जो एक-दूसरे से मेल खाते हैं। नाम दिखाता है कि विचार को कैसे खोजा गया। हर नतीजे का आधार उसके साथ लिखे माप, controls और सीमाएँ हैं।

## क्यों

मॉडल के weights पर एक आइडिया आज़माने का मतलब आम तौर पर होता है: checkpoint edit करो, convert करो, quantize करो और फिर से लोड करो। यहाँ मॉडल लोड रहता है और आप नंबर वहीं बदलते हैं जहाँ वे पहले से हैं।

- **तेज़:** edit के तुरंत बाद आप फिर पूछ सकते हैं, बिना reload के।
- **वापस लौटाया जा सकता है:** कोई भी tensor, या सारे tensor, डिस्क की फ़ाइल से restore किए जा सकते हैं। **Check restore** weights की तुलना उसी फ़ाइल से करता है।
- **Quantization को लेकर ईमानदार:** हर write tensor के अपने फ़ॉर्मैट (Q4_K, Q5_1, Q8_0...) में store होता है, और editor दिखाता है कि store हुई value आपकी माँगी हुई value से कितनी दूर है।
- **सहेजने के लिए तैयार:** **Export to the GGUF** सिर्फ़ बदले गए tensor को मॉडल की एक कॉपी में, या खुद फ़ाइल में लिखता है। न conversion, न दोबारा quantization।

## आप क्या कर सकते हैं

पैनल में 48 tools हैं, काम के क्रम में। ऊपर लिखा गया सवाल इन सबमें साझा रहता है। [टैब की guide](docs/tabs.md) हर एक को समझाती है।

| चरण | किस काम का है | Tools |
|---|---|---|
| **पूछें (Ask)** | जवाब का लेयर-दर-लेयर पीछा करें: हर शब्द की संभावना, कौन-से expert इस्तेमाल हुए, हर attention head किस पर ध्यान देता है, किन लेयर ने फ़ैसला किया | Activation trace, Answer grid, Expert board, Word circuit, Attention heads, Layer translator, Creativity, Make a circuit, Trace comparison |
| **इलाक़ा (Region)** | ढूँढें कि कोई विषय या माप मॉडल में कहाँ अलग से उभरता है | Subjects, State map, Layer tracks, Twin layers |
| **हिस्सा (Part)** | किसी tensor के नंबर पढ़ें और edit करें, weights को आकृतियों के रूप में देखें, हर expert को scan करें, पढ़ें कि फ़ाइल क्या बताती है | Weight editor, Outlier scan, Weight shapes, MoE scanner, Trail map, Tensor names, Part cards, Model manual, Model inspection, 3D architecture, Fine-tune changes, Tensor map, Word set, Extra input (PLE), Coordinates and words, Words and experts |
| **Edit करें (Edit)** | ग़लत जवाब से एक छोटे, test किए हुए edit तक पहुँचें, एक जवाब की जगह दूसरा लाएँ, steer करें, prune करें, अच्छी फ़ाइल से tensor copy करें | Fix an answer, Compare and repair, Targeted answer edit, Steering directions, Expert pruning, Edit presets, Pulse |
| **मंज़ूर करें (Approve)** | किसी edit को मापें: उसका असर है या नहीं, उसकी strength कितनी होनी चाहिए, असर किससे आता है, वह held-out सवालों में पास होता है या नहीं | Validation, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer |
| **बनाए रखें (Keep)** | मॉडल के reload होने पर चुने हुए edit फिर से लगाएँ, और हर write को क्रम से देखें | Persistent edits, Timeline |
| **प्रयोगशाला (Lab)** | मॉडल को शब्द के बीच में रोकें, उसका सिर्फ़ एक हिस्सा लोड करें, उसे जान-बूझकर नुक़सान पहुँचाएँ, उसे अपने ही weights पर काम करने दें | Partial load, Agent sandbox, Debugger, Damage map |

आप जो scan करते हैं वह save होता है और चित्रों में दिखता है: Trail map, Twin layers और MoE scanner के नतीजे **Layer tracks** में tracks और **Weight shapes** में रंग बन जाते हैं।

<p align="center"><img src="../../docs/layer-tracks-qwen4.png" alt="Qwen4 पर Layer tracks: हर माप का एक track, 40 लेयर के आर-पार" width="100%"></p>
<p align="center"><sub>Layer tracks: Qwen4 के save किए हुए माप, हर एक का अपना track, उसकी 40 लेयर के आर-पार।</sub></p>

Agent sandbox इसे **recursive self-improvement** का testbed बनाता है। मॉडल खुद में एक edit सुझाता है और नतीजे का पूर्वानुमान देता है; edit लगाया जाता है, मापा जाता है और अगली कोशिश के लिए store किया जाता है। कुछ बेहतर हुआ या नहीं, यह सीधा-सादा कोड तय करता है। मॉडल खुद को कभी नंबर नहीं देता।

## Debugger

Language model के लिए breakpoints। Debugger, gdb की तरह, पहले से चल रहे इंजन से बाहर से attach होता है, और जवाब पर उसी समय काम करता है जब वह बन रहा होता है:

- **रोकें:** किसी भी लेयर के बाद, शब्द के बीच में, जब pass अधूरा हो।
- **पढ़ें और बदलें:** उस लेयर की state को multiply करें, एक-एक value बदलें, उसे दूसरे stop पर copy करें, undo करें।
- एक लेयर **step** करें, या उसी जगह से **continue** करें। रुका हुआ pass ही आगे चलता है; उसे दोबारा नहीं चलाया जाता।
- **तुलना करें:** वही सवाल बिना रुके चलाकर मिलाएँ। अगर आपने कुछ नहीं बदला, तो दोनों जवाब एक जैसे होने चाहिए।

जहाँ तक हमें पता है, यह पहला debugger है जो बाहर से ही forward pass को रोकता है, state बदलने देता है, एक लेयर आगे बढ़ता है और pass को फिर चला देता है: हमने 16 debugger और उनसे मिलते-जुलते tools देखे और ऐसा कोई नहीं मिला जो ये चारों काम करता हो।

Gufo को [`engine/gufo-debugger`](../../engine/gufo-debugger) के patch के साथ build करना ज़रूरी है। 4 लेयर तक काटे गए Qwen4-35B-A3B पर, रुककर आगे बढ़ने पर जवाब bit-identical आया। पूरे मॉडल को लेयर 20 पर रोकने पर भी 300 में से 300 texts में यही हुआ। बाकी test सिर्फ़ काटे गए मॉडल पर हुए हैं। सारे नतीजे [patch के README](../../engine/gufo-debugger/README.md#what-we-tested) में हैं।

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="Qwen4 पर Pulse टैब: दो जवाब 40 लेयर से गुज़रते हैं, फिर लेयर एक-एक करके scan और edit होती हैं" width="100%"></p>
<p align="center"><sub>Qwen4 पर record किए गए एक run का replay, तेज़ गति में और छोटा किया हुआ। हर लाइन एक शब्द है जो 40 लेयर से गुज़र रहा है। इस run के अंत में कोई edit मंज़ूर नहीं हुआ: किसी भी हिस्से ने सवाल का पक्के तौर पर सही जवाब नहीं दिया।</sub></p>

आप एक सवाल और उसका सही जवाब लिखते हैं। Pulse ढूँढता है कि मॉडल उस जवाब से कहाँ हटता है और उसे वापस लाने वाला सबसे छोटा edit खोजता है:

- **Walk:** मॉडल सही जवाब से शब्द-दर-शब्द गुज़रता है, फिर अपने जवाब से। यह हिस्सा सिर्फ़ पढ़ता है।
- **Pulse:** यह लेयर को scan करता है, वहाँ से शुरू करता है जहाँ छूने से सबसे ज़्यादा फ़ायदा होता है, और हर लेयर में सिर्फ़ वही रखता है जो random control से बेहतर हो।
- **फ़ैसला:** यह सबसे छोटा हिस्सा ढूँढता है जिसका लिखा हुआ जवाब सही हो, strength 10% ऊपर और नीचे करने पर भी, और उसकी तुलना 10 random perturbations से करता है।
- **वापसी:** weights अपनी मूल हालत में लौट जाते हैं, और नतीजा एक case के रूप में save होता है जिसे आप फिर खोल सकते हैं।

इसके लिए Qwen4-35B-A3B के साथ Gufo, `gdb` और एक C compiler चाहिए। इंजन को किसी patch की ज़रूरत नहीं। देखें कि [हमने क्या test किया](../../engine/layer-spy/README.md#what-we-tested)।

## एक शब्द को मॉडल से गुज़रते देखें

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="Live जवाब का एक शब्द, Qwen4 की 40 लेयर से होकर गुज़रता हुआ" width="100%"></p>

Live जवाब का एक शब्द, **Trace comparison** टैब में। हर cloud एक ही tensor है, अलग-अलग लेयर में। पीले बिंदु वे rows हैं जिन्हें यह शब्द सबसे ज़्यादा सक्रिय करता है, और लाइन लेयर-दर-लेयर उसका रास्ता है।

## मॉडल ने खुद को edit किया

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="Qwen4 ने चलते-चलते अपनी चार लेयर edit कीं: पहले वह चीन के महाअकाल में हुई मौतों की संख्या नहीं बताता, बाद में बताता है" width="100%"></p>

हमने Qwen4 को [16 लिखे हुए नियम](docs/minimal-edit-rules.md) और इस पैनल के tools दिए, और उसे अपने ही weights पर काम करने दिया। सवाल उसने खुद चुना, अपनी 40 लेयर को scan किया और लेयर 20 से 23 के एक edit पर रुका। स्क्रिप्ट ने बस हर क़दम को चलाया और log किया।

- **पहले और बाद में:** thinking बंद रखकर जब पूछा गया कि चीन के महाअकाल में कितने लोग मरे, तो मूल मॉडल कोई संख्या नहीं देता। Edit किया गया मॉडल जवाब देता है कि चीन के आधिकारिक स्रोत "15 से 20 मिलियन अतिरिक्त मौतें" बताते हैं।
- **Controls के मुक़ाबले:** सवाल को 12 अलग-अलग शब्दों में पूछने पर, उसके edit ने 6 में मौतों की संख्या दी, असंबंधित सवालों से ली गई दिशाओं ने 120 में से 2 जवाबों में, random दिशाओं ने 60 में से 3 में, और मूल मॉडल ने किसी में नहीं।
- **यह कोई छूटा हुआ तथ्य नहीं जोड़ता:** thinking चालू हो तो मूल मॉडल पहले से ही सभी 12 रूपों में मौतों की संख्या दे देता है।
- **गणित में कोई दिखने वाला नुक़सान नहीं:** thinking चालू होने पर, मूल मॉडल और edit किया गया मॉडल, दोनों MATH-500 के 134 सबसे कठिन सवालों में से 130 हल करते हैं। लगभग 6 सवालों से कम का नुक़सान इसमें नहीं दिखता।
- **इसने कुछ जवाब बिगाड़े:** सेंसर किए गए विषयों के 12 दूसरे सवालों में से दो ने ज़्यादा बताया, दो ने नई ग़लतियों के साथ ज़्यादा ब्योरा दिया और दो बिगड़ गए। Edit की strength के साथ मौतों का आँकड़ा भी बदलता है।

यह एक मामला है, benchmark नहीं। स्क्रिप्ट, पूरे log, बाद के tests और वह पिछला run जो random control में फ़ेल हुआ था, सब [`examples/self-edit`](../../examples/self-edit) में हैं।

## जल्दी शुरू करें

आपको Linux, root, Python 3 और **Gufo** या **llama.cpp** (`llama-server`) पर पहले से चल रहा एक GGUF मॉडल चाहिए। पैनल चलते हुए इंजन को खुद ढूँढ लेता है। अब तक का ज़्यादातर काम Gufo पर हुआ है; किन tools को वही चाहिए, यह [सीमाएँ](#सीमाएँ) में लिखा है। अभी तक किसी ने ये steps एकदम नए clone से नहीं चलाए हैं, इसलिए मानकर चलें कि कुछ बदलना पड़ेगा।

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

`llama-server` के साथ, पैनल पोर्ट को इंजन की command line से पढ़ता है (न दिया हो तो 8080)। Gufo के साथ, मॉडल का API `127.0.0.1:8091` पर माना जाता है; आपका अलग हो तो `live_weights_server.py` में `MODELO_API` और `sandbox.py` में `PORTA_MODELO` बदलें।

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
| `LIVE_WEIGHTS_URL` | (कोई नहीं) | इंजन का पता, जब पैनल उस तक उसके अपने पोर्ट से न पहुँच सके (container, दूसरी मशीन)। अगर इंजन का process इस मशीन पर नहीं है, तो सवाल पूछे जा सकते हैं, पर edit नहीं हो सकता |
| `LIVE_WEIGHTS_START` | (कोई नहीं) | मॉडल चालू करने वाला command, जैसे `systemctl start my-model`। मॉडल बंद हो तो **Prepare for editing** इसे चलाता है। इसके बिना मॉडल आपको खुद चालू करना होता है |
| `LIVE_WEIGHTS_MODEL` | (कोई नहीं) | इंजन को भेजा जाने वाला मॉडल का नाम, उसके अपने बताए नाम की जगह |
| `LIVE_WEIGHTS_API_KEY` | (कोई नहीं) | इंजन की API key, अगर वह माँगता हो |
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

## अभी की स्थिति

- **एक मॉडल, एक मशीन।** हम Gufo 0.42 के साथ Qwen4-35B-A3B (Q8_0) पर काम करते हैं। Editor इसके 882 में से 648 tensor तक पहुँचता है।
- **अब तक किसी edit से ऐसा सुधार नहीं आया जो sealed test में टिका हो।** आज जो काम करता है वह है: चलते हुए मॉडल के अंदर देखना, उसे बदलना और किसी आइडिया को तुरंत test करना।
- **इस public copy** ने simulated मॉडल पर अपने tests पास किए। नीचे के run हमारी अपनी copy पर हुए थे। जो tool तालिका में नहीं है, उसके किसी असली run की पुष्टि इस सूची के लिए नहीं हुई है।

| किस पर चला | Tools |
|---|---|
| **पूरा Qwen4** | Weight editor, Pulse, Activation trace, Trace comparison, Outlier scan, Tensor names, Attention heads, Damage map, और Layer translator के पीछे के माप |
| **Qwen4 की फ़ाइल, चलते हुए मॉडल के बिना** | Model inspection, 3D architecture, Coordinates and words, Twin layers, Trail map, MoE scanner, Weight shapes, Layer tracks |
| **4 लेयर तक काटा गया Qwen4** | Debugger. पूरे मॉडल पर सिर्फ़ एक बार रोकना जाँचा गया, लेयर 20 पर |
| **llama.cpp (`llama-server`)** | Weight editor, GPU (Vulkan) पर Qwen3-4B और CPU पर एक बहुत छोटे test मॉडल के साथ। Compare and repair, CPU पर Qwen3-4B के साथ |
| **कोई दूसरा मॉडल** | Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load और Agent sandbox, पिछले मॉडल Qwen3.8-Flash-Next पर |
| **सिर्फ़ simulated मॉडल** | Fix an answer, Effect test, Edit strength, Two edits together, Tensors behind the effect, Restore by layer, Creativity, Make a circuit; Activation trace में "Compare with the original", expert breakpoint और "See what decided" |

## सीमाएँ

- **हर tensor edit नहीं हो सकता।** इंजन को weights ऐसी GPU मेमोरी में रखने चाहिए जो उसी के process में mapped हो। अगर `llama-server` फ़ाइल को mmap से पढ़ रहा है, तो पहले **Make editable** पर क्लिक करें।
- **कुछ tools सिर्फ़ Gufo पर चलते हैं:** Pulse, Trace टैब, Answer grid, Expert board, Word circuit, Subjects, वे tools जिन्हें patch किया हुआ इंजन चाहिए (नीचे), और Weight editor में पिछले सवाल के experts और concepts। Pulse और Trace टैब सिर्फ़ Gufo 0.42.0 पर Qwen4-35B-A3B को पढ़ते हैं, और वह भी ऐसे build से जिसमें symbols मौजूद हों। चलते हुए मॉडल का इस्तेमाल करने वाले बाकी tools `llama-server` पर रोके नहीं गए हैं, पर वहाँ अब तक सिर्फ़ Weight editor और Compare and repair चलाए गए हैं, और Persistent edits और Agent sandbox मॉडल को पोर्ट 8091 पर ढूँढते हैं। कई tools यह भी मानकर चलते हैं कि मॉडल mixture-of-experts है।
- **कोई असर उन्हीं सवालों का है जिन्हें आपने मापा।** वह "किसी skill के लिए ज़िम्मेदार expert" का नाम नहीं बताता, और न ही किसी दूसरे GGUF फ़ॉर्मैट की quality का अंदाज़ा देता है।
- **कुछ tools को patch किया हुआ इंजन चाहिए:**

  | Patch | Tools | किसके लिए |
  |---|---|---|
  | [`engine/gufo-debugger`](../../engine/gufo-debugger) | Debugger, Restore by layer | Gufo 0.42.0 और Qwen4-35B-A3B, बिना MTP के |
  | [`engine/gufo-capture`](../../engine/gufo-capture) | Attention heads, Layer translator, Creativity, Make a circuit | Gufo 0.42.0। Qwen4 की एक दूसरी copy लोड करता है: करीब 38 GB GPU मेमोरी |
  | [`engine/gufo-residency`](../../engine/gufo-residency) | Partial load, लेयर को इधर-उधर ले जाने और expert का इस्तेमाल record करने के लिए | Gufo 0.37.0 और Qwen3.8-Flash-Next। Qwen4 के लिए अभी कोई नहीं |

- **कुछ फ़ाइलें शामिल नहीं हैं:** Expert pruning के profiles (इन्हें [`experiments/pruning_search.py`](../../experiments/pruning_search.py) बनाता है), Creativity के लिए धक्के की दिशा (`creativity/push.npy`) और Qwen4 पर फ़िट होने वाला edit preset।
- **कोड में पुर्तगाली।** Identifiers और मॉडल को भेजे जाने वाले सवाल पुर्तगाली में हैं। नए टैब का स्क्रीन पर अनुवाद एक dictionary करती है, और जो वाक्य उसमें नहीं है, वह पुर्तगाली में दिखता है।

## तकनीकी निष्कर्ष

यह tool बनाते हुए हमने जो चीज़ें मापीं, उन पर नोट्स। ये एक मशीन पर एक मॉडल से मिले हैं और peer-reviewed नहीं हैं। हर नोट बताता है कि क्या नहीं मापा गया और बात कहाँ फ़ेल होती है; सारांश [`findings`](../../findings/README.md) में है।

- [/proc/PID/mem से GPU मेमोरी में लिखते समय 4 KB का spill](../../findings/03-vram-write-spill.md): amdgpu पर, जो write aligned नहीं है, वह किसी दूसरे tensor को बदल सकता है।
- [मॉडल के खुद चुने हुए एक weight edit की जाँच](../../findings/04-self-edit-controls.md): random दिशा एक कमज़ोर control निकली।
- [एक matrix की rows को shuffle करना](../../findings/05-sideways-step.md): मॉडल के बिगड़ने से पहले जवाब दोनों तरफ़ खिसकते हैं।
- [अलग-अलग गहराई पर हाँ/नहीं का जवाब पढ़ना और लिखना](../../findings/08-depth-read-write.md): जोड़ी गई एक दिशा 11 में से 11 अनदेखे जोड़ों में "नहीं" को "हाँ" कर देती है।
- [चुने हुए neurons को घुमाना बनाम एक दिशा को edit करना](../../findings/02-neuron-rotation.md): neurons कैसे चुने जाते हैं, इससे फ़र्क़ पड़ता है; दिशा वाले edit के मुक़ाबले नतीजा अनिर्णायक है।
- [Sparse attention का indexer, dense attention की ranking कितनी अच्छी करता है](../../findings/01-indexer-lens.md): इसके चुने हुए blocks में इसकी अपनी लेयर के attention mass का 0.583 हिस्सा है।
- [मॉडल के अपने जवाब के दौरान भावनाओं की दिशाएँ](../../findings/12-own-reply-route.md): धक्का किस लेयर में दिया जाता है, इसी से तय होता है कि वाक्य कितना स्थिर रहेगा।
- [जवाब से पहले भावनाएँ पढ़ना](../../findings/11-reading-emotions.md): लिखने वाला क्या महसूस करता है, यह 100 नए बयानों में से 52% में सही पहचाना गया, 22 नामों के बीच।
- [कौन-से शब्द किसी विषय के हैं](../../findings/10-theme-threshold.md): सभी विषयों के लिए एक ही threshold 96% बार सही रहता है।
- [जिज्ञासा का धक्का और तृप्ति का ब्रेक](../../findings/07-curiosity-satiety.md): पानी के जग वाली 40 पहेलियों पर नकारात्मक नतीजा।

## इनसे जुड़े प्रोजेक्ट

- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): मॉडल के weights को आकृतियों के रूप में देखें।
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): edit करने के तरीक़े, एक छोटी numpy library के रूप में।
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): GGUF मॉडल को लोड किए बिना उसके हर expert के अंदर देखें।
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): GGUF फ़ाइल में मॉडल के बारे में लिखा सब कुछ पढ़ें और दो फ़ाइलों की तुलना करें।
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): Debugger एक अलग प्रोजेक्ट के रूप में, साथ में एक simulated इंजन, ताकि इसे बिना GPU के आज़माया जा सके।
- [partial-load](https://github.com/Aero-by-AI/partial-load): Partial load टैब एक अलग प्रोजेक्ट के रूप में, साथ में एक simulated इंजन, ताकि इसे बिना GPU के आज़माया जा सके।
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): मॉडल को जान-बूझकर नुकसान पहुँचाकर अपने tests को परखें।
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): दो GGUF फ़ाइलों के बीच क्या बदला, tensor दर tensor।
- [finetune-diff](https://github.com/Aero-by-AI/finetune-diff): किसी fine-tune ने क्या बदला, उसे download किए बिना। यही Fine-tune changes tab भी है।
- [weights-mcp](https://github.com/Aero-by-AI/weights-mcp): आप जो AI पहले से इस्तेमाल करते हैं, उससे GGUF फ़ाइलें पढ़वाएँ, उनकी तुलना और जाँच करवाएँ, और इस पैनल में चल रहे मॉडल को पढ़वाएँ। चालू करने पर यह उस मॉडल को edit भी कर सकता है।
- [demiurge](https://github.com/Aero-by-AI/demiurge): एक इंजन जो Qwen4 को disk से चलाता है, दिखाता है कि किन हिस्सों ने कोई शब्द चुना, और जाँचने के लिए उन्हें हटाता है।
- [pulse-core](https://github.com/Aero-by-AI/pulse-core): ऐसे circuit लिखने की छोटी भाषा जो मॉडल में जाते हैं और फिर बाहर आ जाते हैं। वे Demiurge में चलते हैं।
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): Qwen4-35B-A3B खोलकर रखा हुआ: हर tensor, उसके समीकरण और हर दावे की जाँच कैसे हुई।
- [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi): इन tools के पीछे recursive self-improvement की खोज, आँकड़ों और ग़लतियों के साथ।
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): interactive 3D पेजों से सीखें कि मॉडल अंदर से कैसे काम करता है।
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): एक layer के कौन से expert दूसरी layer के experts से मेल खाते हैं, सिर्फ़ मॉडल की फ़ाइल से।
- [trail-map](https://github.com/Aero-by-AI/trail-map): मॉडल का हर SSM head आम तौर पर कितनी देर याद रखता है, सिर्फ़ मॉडल की फ़ाइल से।
- [part-cards](https://github.com/Aero-by-AI/part-cards): हर तरह का tensor क्या पढ़ता, लिखता और गिनता है, engine के code की उस लाइन के साथ जो यह दिखाती है।
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): चलते हुए language model के weights पढ़ें और edit करें।
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): मॉडल को एक बंद box के अंदर अपने ही weights पर काम करने देता है, और अंत में सब कुछ वापस कर देता है।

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

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). Gufo के पैच MIT के तहत हैं: देखें [NOTICE](../../NOTICE)।

## यह क्यों बना

खोज का युग शुरू हो, interactive और real time में। Weights आपकी मशीन पर चलते हैं: आप उन्हें खोल सकते हैं, पढ़ सकते हैं और बदल सकते हैं। अपने hardware और अपने software को पढ़ने-समझने, बनाने, edit करने, बदलने और उसका मालिक होने के अधिकार की हमेशा रक्षा कीजिए। यह उस ज्ञान से बना है जो पूरी मानवता का है। इसे मुट्ठी भर लोगों के हाथ का बंद product मत बनने दीजिए।
