[English](../../../docs/README.md) · [中文](../../zh/docs/README.md) · **हिन्दी** · [Español](../../es/docs/README.md) · [العربية](../../ar/docs/README.md) · [Hrvatski](../../hr/docs/README.md) · [Български](../../bg/docs/README.md) · [Italiano](../../it/docs/README.md) · [Deutsch](../../de/docs/README.md)

# Documentation

अगर आप live-weights को इस्तेमाल करना, स्क्रिप्ट से चलाना या बदलना चाहते हैं, तो यहाँ से शुरू करें। प्रोजेक्ट क्या है, यह [मुख्य README](../README.md) में है।

| Guide | किस लिए पढ़ें |
|---|---|
| [शुरुआत करें](getting-started.md) | Install करना, पैनल खोलना, पहला edit करना और उसे undo करना |
| [टैब](tabs.md) | हर टैब क्या करता है, step by step, और अपने पीछे क्या चालू छोड़ता है |
| [यह कैसे काम करता है](internals.md) | चलते हुए मॉडल को कैसे ढूँढा, edit किया और वापस पहले जैसा किया जाता है |
| [HTTP API, command line और MCP](api.md) | इसे स्क्रिप्ट से चलाना या कोई agent जोड़ना |
| [Troubleshooting](troubleshooting.md) | किसी error message का मतलब देखना |
| [कोड बदलना](development.md) | टैब जोड़ना, tests चलाना |
| [कौन-सी फ़ाइल क्या करती है](files.md) | Repository में अपना रास्ता ढूँढना |

किसी एक tool के बारे में:

- [Partial load](partial-load.md)
- [सबसे छोटे edit के 16 नियम](minimal-edit-rules.md)
- [Gufo के लिए लेयर breakpoints](../../../engine/gufo-debugger/README.md) और [उनका protocol](../../../engine/gufo-debugger/PROTOCOL.md)
- [Gufo के लिए attention capture, heads बंद करना और state में धक्का](../../../engine/gufo-capture/README.md)
- [लेयर को इधर-उधर ले जाना और expert का इस्तेमाल record करना](../../../engine/gufo-residency/README.md)
- [Layer spy](../../../engine/layer-spy/README.md)
- [उदाहरण: एक जवाब को दूसरे से बदलना](../../../examples/answer-swap/README.md)
- [उदाहरण: मॉडल अपने ही weights के लिए एक edit चुनता है](../../../examples/self-edit/README.md)

## यहाँ इस्तेमाल हुए शब्द

| शब्द | मतलब |
|---|---|
| Tensor | Weights का एक नाम वाला block, जैसे `blk.20.ffn_down_shexp.weight`। `blk.20` का मतलब है लेयर 20 |
| Row, column, block | Tensor के अंदर की जगह। Expert वाले tensor में हर block एक expert है |
| Expert | Mixture-of-experts मॉडल की किसी लेयर के छोटे networks में से एक। Router हर शब्द के लिए इनमें से कुछ चुनता है |
| दिशा (direction) | नंबरों की एक सूची, मॉडल की state के हर dimension के लिए एक। इसे हटाने का मतलब है कि लेयर इस दिशा में लिखना बंद कर देती है |
| Strength | Edit किसी दिशा में कितनी दूर तक जाता है। 0 यानी कोई बदलाव नहीं, 1 यानी ablation, 2 यानी reflection |
| Ablation | लेयर जो लिखती है, उसमें से एक दिशा को हटाना। Strength 2 पर दिशा हटने के बजाय उलट जाती है: reflection |
| Amplification | इसका उल्टा: लेयर उस दिशा में ज़्यादा लिखती है |
| Random control | वही edit, पर random दिशा या random नंबरों के साथ। जो असर control में भी दिखे, वह असर नहीं है |
| Restore | GGUF फ़ाइल से मूल bytes वापस copy करना |
