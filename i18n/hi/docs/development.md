[English](../../../docs/development.md) · [中文](../../zh/docs/development.md) · **हिन्दी** · [Español](../../es/docs/development.md) · [العربية](../../ar/docs/development.md) · [Hrvatski](../../hr/docs/development.md) · [Български](../../bg/docs/development.md) · [Italiano](../../it/docs/development.md) · [Deutsch](../../de/docs/development.md)

# कोड बदलना

वापस [documentation](README.md) पर। [कौन-सी फ़ाइल क्या करती है](files.md) में हर फ़ाइल की सूची है।

न कोई build step है, न framework: `numpy` और `gguf` के साथ Python, और एक HTML फ़ाइल। स्क्रीन और messages अंग्रेज़ी में हैं; कोड के नाम पुर्तगाली में।

## Tests चलाना

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

इनके लिए Linux चाहिए, पर मॉडल, GPU या root नहीं। ये बनावटी मॉडल और simulated मेमोरी पर चलते हैं।

Debugger को बिना GPU के आज़माने के लिए [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py) इस्तेमाल करें।

## कोई पेज edit करना

हर पेज `panel.html` का एक section है, जो `<!-- ===== TAB name (was name.html) ===== -->` के नीचे होता है। फ़ाइल बदलने पर सर्वर उसे फिर से पढ़ता है, इसलिए पेज reload करना काफ़ी है। Python फ़ाइलों में बदलाव के लिए restart चाहिए; मॉडल के edit बने रहते हैं, पर **Undo** की history चली जाती है।

## टैब जोड़ना

1. **`tabs.py`:** एक section, जिसका header `# ===== mytab (was mytab.py) =====` हो, और दो functions:
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   Route का रूप `def f(session, q)` होता है। यह dictionary लौटाता है, और मना करने के लिए `pv.fim('message')` बुलाता है।
2. **`live_weights_server.py`:** `ROTAS.update(tabs.mytab_rotas())` से routes जोड़ें, फ़ाइल के अंत में `tabs.mytab_ligar(...)` call करें, और पेज को `_trata` में serve करें।
3. **`panel.html`:** पेज का section, और `ABAS` में एक entry।
4. **`tests.py`:** `GRUPOS` में एक group।

## Weights पर लिखने वाले कोड के नियम

- `pv.iniciar(...)` से reservation लें, ताकि दो jobs कभी आपस में न टकराएँ।
- लिखने से पहले `pv.tomar(session, tab, tensor)` से ownership लें, और `pv.devolver(...)` से लौटाएँ।
- Session को छूते समय `srv.TRAVA` पकड़े रखें।
- Weights को `finally` में लौटाएँ, और जाँचें कि कुछ भी फ़ाइल से अलग नहीं है।
- हर असर की तुलना उतने ही बड़े random control से करें।
