[English](../../../docs/getting-started.md) · [中文](../../zh/docs/getting-started.md) · **हिन्दी** · [Español](../../es/docs/getting-started.md) · [العربية](../../ar/docs/getting-started.md) · [Hrvatski](../../hr/docs/getting-started.md) · [Български](../../bg/docs/getting-started.md) · [Italiano](../../it/docs/getting-started.md) · [Deutsch](../../de/docs/getting-started.md)

# शुरुआत करें

वापस [documentation](README.md) पर।

## आपको क्या चाहिए

- Linux और root। सर्वर दूसरे process की मेमोरी पढ़ता और लिखता है।
- `venv` के साथ Python 3।
- एक GGUF मॉडल जो पहले से लोड हो: [Gufo](https://github.com/gufo-org/gufo) से GPU पर, या [llama.cpp](https://github.com/ggml-org/llama.cpp) के `llama-server` से GPU (Vulkan के साथ जाँचा गया) या CPU पर। ज़्यादातर काम Gufo 0.42 और Qwen4-35B-A3B Q8_0 के साथ हुआ है; [कुछ tools सिर्फ़ वहीं चलते हैं](../README.md#सीमाएँ)। CPU पर `llama-server` को `--no-repack` के साथ चालू करें; **Make editable** बटन को `gdb` चाहिए।
- `iptables` और `ss`। जब तक मॉडल edit हो रहा हो, सर्वर इनसे दूसरे प्रोग्रामों को उससे दूर रखता है।

सिर्फ़ कुछ tools के लिए:

| Tool | और क्या चाहिए |
|---|---|
| K-quants (Q4_K, Q5_K...) और Q4_0 से Q5_1 तक को edit करना | llama.cpp की `libggml-base.so` |
| Weight editor में देखना कि किसी सवाल में कौन-से expert इस्तेमाल हुए | `gdb` |
| Pulse और दोनों Trace टैब | `gdb` और एक C compiler (`gcc` या `clang`) |
| Debugger | [इस patch](../../../engine/gufo-debugger) के साथ build किया हुआ Gufo |
| Partial load: लेयर ले जाना, expert record करना | [इस patch](../../../engine/gufo-residency) के साथ build किया हुआ Gufo |
| Trace टैब, Agent sandbox | `systemd` |
| Agent sandbox | एक agent प्रोग्राम |

## Install

```sh
git clone https://github.com/Aero-by-AI/live-weights
cd live-weights
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## चालू करना

पहले अपना मॉडल लोड करें। फिर:

```sh
sudo venv/bin/python -u live_weights_server.py
```

पैनल पोर्ट 8198 पर है। `llama-server` के साथ, पैनल पोर्ट को इंजन की command line से पढ़ता है (न दिया हो तो 8080)। Gufo के साथ, मॉडल का API `127.0.0.1:8091` पर माना जाता है; आपका अलग हो तो `live_weights_server.py` में `MODELO_API` और `sandbox.py` में `PORTA_MODELO` बदलें।

## कौन edit कर सकता है

इसी बात पर लोग चौंकते हैं। **जिस मशीन पर मॉडल है, उसी का browser देख सकता है पर edit नहीं कर सकता**। वहाँ मॉडल खुद agent बनकर चल रहा हो सकता है, इसलिए सर्वर local requests को आपकी तरफ़ से आया हुआ नहीं मानता। SSH tunnel भी local ही गिना जाता है।

Edit करने के दो तरीक़े हैं:

1. **दूसरे कंप्यूटर से।** सर्वर चालू करते समय उसके नेटवर्क को अनुमति दें, फिर वहाँ से `http://MACHINE:8198/` खोलें:
   ```sh
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py
   ```
   आपके लिखे हुए नेटवर्क का हर दूसरा कंप्यूटर बिना पासवर्ड के edit कर सकता है। सिर्फ़ भरोसे वाले नेटवर्क लिखें, या `192.168.1.20/32` जैसा एक ही address।
2. **उसी मशीन पर किसी स्क्रिप्ट से,** owner key के साथ। [API guide](api.md#कौन-क्या-call-कर-सकता-है) देखें।

Default रूप से सिर्फ़ वही मशीन connect कर सकती है, इसलिए नए install में आप सब कुछ देख सकते हैं और कुछ बदलता नहीं।

## आपका पहला edit

1. दूसरे कंप्यूटर से पैनल खोलें। Header में मॉडल, कितने tensor edit हो सकते हैं और अभी क्या edit किया हुआ है, यह दिखता है।
2. **Weight editor** में, **Test on the model** के नीचे एक सवाल लिखें और पूछें। जवाब याद रखें।
3. Filter में `ffn_down_shexp` लिखें और मॉडल के बीच की कोई लेयर चुनें।
4. **multiply by**, `0.5`, और **whole tensor** चुनें, फिर **Apply** पर क्लिक करें।
5. वही सवाल फिर पूछें। Reload की ज़रूरत नहीं।
6. **Undo** या **Restore this tensor** पर क्लिक करें। Header में edit किए गए tensor की संख्या 0 दिखनी चाहिए।

जब तक कोई भी weight फ़ाइल से अलग है, मशीन के दूसरे प्रोग्राम मॉडल तक नहीं पहुँच सकते। सब कुछ restore होने के थोड़ी देर बाद पोर्ट फिर खुल जाता है।

## Undo, हर हाल में

| आप क्या चाहते हैं | क्या इस्तेमाल करें |
|---|---|
| एक क़दम पीछे जाना | **Undo**। यह पिछले 40 operations रखता है, हर एक 256 MB तक |
| एक tensor को मूल हालत में लाना | **Restore this tensor** |
| सब कुछ मूल हालत में लाना | **Restore all** |
| जाँचना कि सब कुछ वापस आ गया | **Check restore**, Weight editor में। यह weights, मॉडल के जवाब और panel की सहेजी हुई स्थिति को अलग-अलग दिखाता है। जवाबों की जाँच के लिए, edit करने से पहले एक बार **Save reference** पर क्लिक करें |
| चाहे जो हुआ हो, नए सिरे से शुरू करना | मॉडल को reload करें। Edit सिर्फ़ उसकी मेमोरी में रहते हैं |

GGUF फ़ाइल में तभी लिखा जाता है जब आप **Export to the GGUF** इस्तेमाल करें।

## इसे चालू रखना

[`deploy/live-weights.service`](../../../deploy/live-weights.service) systemd unit का एक उदाहरण है। Paths और `PESOS_REDES` अपने हिसाब से बदलें, इसे `/etc/systemd/system/` में copy करें और enable करें।

## Settings

| Variable | Default | मतलब |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | वे नेटवर्क जिन्हें पैनल खोलने की अनुमति है, comma से अलग |
| `PESOS_GGML` | कुछ नहीं | `libggml-base.so` का path। इसे `lib/` में भी रखा जा सकता है |
| `PESOS_SKILL` | `skill/SKILL.md` | Sandbox में agent को दिए जाने वाले निर्देश |
| `PESOS_AGENTE` | PATH में मौजूद `claude` | Sandbox में चलने वाला agent प्रोग्राम |
| `PESOS_API` | `http://127.0.0.1:8198/api/` | `mcp_server.py` को पैनल यहाँ मिलता है |
| `PESOS_EXPORTS` | `exports/` | मॉडल की export की गई कॉपियाँ यहाँ जाती हैं |
| `LIVE_WEIGHTS_URL` | कुछ नहीं | इंजन का पता, जब पैनल उस तक उसके अपने पोर्ट से न पहुँच सके (container, दूसरी मशीन)। अगर इंजन का process इस मशीन पर नहीं है, तो सवाल पूछे जा सकते हैं, पर edit नहीं हो सकता |
| `LIVE_WEIGHTS_START` | कुछ नहीं | मॉडल चालू करने वाला command, जैसे `systemctl start my-model`। मॉडल बंद हो तो **Prepare for editing** इसे चलाता है। इसके बिना मॉडल आपको खुद चालू करना होता है |
| `LIVE_WEIGHTS_MODEL` | कुछ नहीं | इंजन को भेजा जाने वाला मॉडल का नाम, उसके अपने बताए नाम की जगह |
| `LIVE_WEIGHTS_API_KEY` | कुछ नहीं | इंजन की API key, अगर वह माँगता हो |
| `HF_TOKEN` | कुछ नहीं | **Fine-tune changes** में सीमित पहुँच वाले (gated) मॉडलों के लिए Hugging Face token। यह सिर्फ़ huggingface.co को भेजा जाता है |

आगे: [हर टैब क्या करता है](tabs.md)।
