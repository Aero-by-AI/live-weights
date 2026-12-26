[English](../../../docs/files.md) · [中文](../../zh/docs/files.md) · **हिन्दी** · [Español](../../es/docs/files.md) · [العربية](../../ar/docs/files.md) · [Hrvatski](../../hr/docs/files.md) · [Български](../../bg/docs/files.md) · [Italiano](../../it/docs/files.md) · [Deutsch](../../de/docs/files.md)

# कौन-सी फ़ाइल क्या करती है

वापस [README](../README.md) पर।

कोड कुछ बड़ी फ़ाइलों में है, जो sections में बँटी हैं। हर section एक header से शुरू होता है, इसलिए कोई tool ढूँढना आसान है: `tabs.py` में `# ===== answer_edit` खोजें, या `panel.html` में `TAB answer_edit`। टैब की ids, API routes और data folders एक ही नाम इस्तेमाल करते हैं। Functions के आगे tool का नाम होता है (`answer_edit_ligar`, `steering_ligar`); identifier का बाकी हिस्सा पुर्तगाली में है।

| फ़ाइल | क्या करती है |
|---|---|
| `live_weights.py` | Core। मॉडल का process ढूँढता है, GGUF फ़ाइल के हर tensor को GPU-mapped मेमोरी में उसके block से मिलाता है, पढ़ता है, लिखता है, फिर से quantize करता है और restore करता है। वे हिस्से भी यहीं हैं जो हर tool साझा करता है: जवाब जाँचने वाला कोड और statistics (McNemar, Holm, intervals), weights का इकलौता reservation (एक समय में एक job, और मना करते समय बताया जाता है कि कौन और कब से इस्तेमाल कर रहा है), और यह record कि किस टैब ने कौन-सा tensor और कौन-सी rows edit कीं |
| `live_weights_server.py` | पोर्ट 8198 पर web server और editor के अपने routes: tensor की सूची, values की table, scans, save किए गए edit, दिशाएँ, पिछले सवाल में इस्तेमाल हुए expert |
| `panel.html` | सारे पेज एक फ़ाइल में: पहले टैब वाला पैनल, फिर `<!-- ===== TAB name` के नीचे हर टैब का एक section। टैब जो section माँगता है, सर्वर उसे काटकर देता है; फ़ाइल में किया गया बदलाव अगली request पर live हो जाता है |
| `panel.css` | साझा theme |
| `measurements.py` | मापना। `agent_sandbox`: बनाए गए tasks जिनके जवाब पता हैं, calibration, किसी candidate edit का test (स्क्रीन पर *triage*), ऐसा log जिसे सिर्फ़ कोड लिखता है। `medida`: paired तुलना और token के log-probabilities से निकला continuous score। `conhecer`: मॉडल के लिए खुद को जाँचने के tools (summaries, spectra, router, concept की खोज)। `caminho`: एक लेयर छोड़ना या किसी matrix की rank घटाना, उन्हीं सवालों पर मूल मॉडल के मुक़ाबले मापकर। `grader`: सीधे-सादे कोड से तय करता है कि किसी edit से कुछ बेहतर हुआ या नहीं (सवालों का sealed set, controls, Brier से score किए गए पूर्वानुमान, हर कोशिश की याद, पहले से तय promotion rule)। `regras`: नियमों से tensor के नाम |
| `tabs.py` | टैब। `answer_edit`: एक सवाल का जवाब बदलता है। `steering`: उदाहरणों से मिली दिशा, जिसे on/off स्विच बना दिया गया। `state_map`: मापा गया हर सवाल कहाँ पड़ता है। `tensor_names`: tensor के नाम माप से, अंदाज़े से नहीं। `validation`: एक edit को मंज़ूर या नामंज़ूर करता है, ऐसे सवालों पर जो उसे बनाने में इस्तेमाल नहीं हुए। `presets`: दूसरों के काम से लिए गए तैयार edit, हर एक random control के मुक़ाबले मापा हुआ। `outlier_scan`: baseline, जवाब पता चल जाने के बाद ख़र्च हुई reasoning, हर 2D matrix में outliers का scan। `expert_pruning`: pruning profiles जो चालू और बंद होते हैं। `persistent_edits`: मॉडल के reload होने पर चुने हुए edit फिर से लगाता है (default रूप से बंद)। `partial_load` और `expert_usage`: VRAM और RAM के बीच लेयर, expert के इस्तेमाल की recordings और उनका analysis, sparse GGUF copies। `pulse`: सही जवाब और मॉडल के अपने जवाब को लेयर से गुज़ारता है, फिर सही जवाब लाने वाला सबसे छोटा edit खोजता है। `debugger`: patch किए हुए इंजन के ज़रिए मॉडल को किसी लेयर पर रोकता है, उसकी state दिखाता और बदलता है, step करता है, आगे चलाता है और log रखता है। `trace`: हर शब्द का लेयर से और tensor के ऊपर से रास्ता, edit की मूल से तुलना, expert breakpoint, शब्द किस चीज़ से तय हुआ |
| `layer_reader.py` | Pulse टैब के पीछे का reader, अपने अलग process में, मेमोरी limit के साथ: हर शब्द की संभावना, हर लेयर की state, दो जवाबों के बीच की दिशा और दोनों रास्तों का चित्र। सिर्फ़ पढ़ता है |
| `trace/trabalhador.py` | Trace टैब के पीछे का process: सवाल को एक-एक token करके पूछता है और हर लेयर की state भेजता है। इंजन को `layer_reader.py` के ज़रिए पढ़ता है |
| `trace/leitor.py` | `layer_reader.py` और साथ में वह सब जो Trace टैब को तैयार जवाब से चाहिए: हर लेयर के expert, पूरी state, हर लेयर ने किसी शब्द में क्या जोड़ा |
| `trace/toque.py` | कोई शब्द हर tensor को कहाँ छूता है, मॉडल के अपने ही arithmetic से |
| `trace/preparar.py` | Trace comparison के लिए background में tensor को बिंदुओं के cloud के रूप में बनाता है |
| `sandbox.py`, `sandbox_worker.py` | Sandbox (messages में *cage*): मॉडल agent बनकर खुद पर काम करता है, बिना नेटवर्क और आपकी फ़ाइलों तक पहुँच के, एक ऐसे gate से होकर जो budget लागू करता है और हर edit से पहले hypothesis और पूर्वानुमान माँगता है। Owner key, और weight edit होने के दौरान मॉडल का पोर्ट बंद करना भी यहीं है। `sandbox_worker.py` वह हिस्सा है जो sandbox के अंदर चलता है |
| `mcp_server.py` | MCP server (stdio) जो agent को ये tools देता है |
| `skill/SKILL.md` | वह procedure जिसे agent follow करता है |
| `cli.py` | पिछले मॉडल (48 लेयर) पर हुए काम की एकबारगी माप वाली scripts, subcommands के रूप में। `longos`: लंबी मापों की queue। `delta_sinal`: edit किया हुआ tensor किसी एक दिशा में मूल से अलग है या नहीं। `sonda_ativ`: मॉडल के जवाब देते समय GPU के कौन-से blocks बदलते हैं |
| `tests.py` | सारे tests। इनके लिए Linux चाहिए, पर मॉडल, GPU या root नहीं। `venv/bin/python tests.py` हर group चलाता है; `tests.py unificacao`, `tests.py partial_load`, `tests.py debugger`, `tests.py pulse`, `tests.py trace` या `tests.py regras` एक group चलाता है |
| `experiments/pruning_search.py` | Pruning profiles की खोज: वे हिस्से जिनका arithmetic में इस्तेमाल नहीं होता। `experiments/corte2.json` लिखता है, जो Expert pruning टैब को चाहिए और repository में शामिल नहीं है |
| `deploy/live-weights.service` | Systemd unit का उदाहरण |
| `engine/gufo-residency/` | लेयर ले जाने और expert का इस्तेमाल record करने का patch, Gufo 0.37.0 और Qwen3.8-Flash-Next के लिए, अपने README, एक sample workload और command के रूप में analysis के साथ |
| `engine/gufo-debugger/` | लेयर breakpoints का patch, Gufo 0.42.0 और Qwen4-35B-A3B के लिए, अपने README, protocol, acceptance tests, test मॉडल काटने वाली स्क्रिप्ट और एक simulated इंजन के साथ |
| `engine/layer-spy/` | एक छोटा C प्रोग्राम जो चलते हुए इंजन से हर लेयर की state copy करता है। सिर्फ़ पढ़ता है, patch नहीं चाहिए। पहली बार इस्तेमाल पर build होता है। Pulse और Trace टैब इसे इस्तेमाल करते हैं |
| `docs/minimal-edit-rules.md` | वे 16 नियम जो Qwen4 को अपने weights edit करने से पहले मिले |
| `examples/self-edit/` | वह run जिसमें मॉडल ने अपने ही weights के लिए एक edit चुना: स्क्रिप्ट, नियम जैसे मॉडल को मिले थे, जाँच और दो runs के पूरे log |
| `examples/answer-swap/` | पूरा किया हुआ उदाहरण: किसी सवाल की अंतिम hidden state पढ़ें और उसका जवाब बदल दें। पिछले मॉडल पर चलाया गया |
