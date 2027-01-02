<div dir="rtl">

[English](../../../docs/api.md) · [中文](../../zh/docs/api.md) · [हिन्दी](../../hi/docs/api.md) · [Español](../../es/docs/api.md) · **العربية** · [Hrvatski](../../hr/docs/api.md) · [Български](../../bg/docs/api.md) · [Italiano](../../it/docs/api.md) · [Deutsch](../../de/docs/api.md)

# واجهة HTTP API وسطر الأوامر وMCP

العودة إلى [التوثيق](README.md).

كل ما تفعله اللوحة يمر عبر `http://127.0.0.1:8198/api/NAME`. تُمرَّر المعاملات في سلسلة الاستعلام (query string) أو في متن بصيغة JSON، ويأتي الرد بصيغة JSON. ويأتي الخطأ على شكل <code dir="ltr">&#123;&#34;erro&#34;: &#34;...&#34;&#125;</code> مع رمز الحالة 400 أو 403 أو 500.

الأسماء بالبرتغالية. وتجد أدناه ترجمة ما تحتاج إليه منها. لم تستقر الواجهة بعد: قد تتغير الأسماء.

## من يحق له استدعاء ماذا

| الجهة المستدعية | يحق لها القراءة والسؤال | يحق لها التعديل |
|---|---|---|
| حاسوب آخر ضمن `PESOS_REDES` | نعم | نعم |
| الجهاز نفسه | نعم | بمفتاح المالك فقط |
| أي جهة أخرى | لا | لا |

يُنشأ المفتاح عند أول تشغيل. أرسله في الترويسة `X-Pesos-Dono`:

<div dir="ltr">

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

</div>


## القراءة

<div dir="ltr">

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

</div>


| المسار | المعاملات | ما يعيده |
|---|---|---|
| `estado` | | النموذج، والمحرّك، والموتّرات التي عُثر عليها، وما هو معدَّل (`editados`)، والسجل السابق |
| `tensores` | | كل الموتّرات: الاسم، والنوع، والشكل، والبايتات، والعنوان، وهل يمكن تعديل الموتّر وهل هو معدَّل |
| `ler` | `t` الموتّر، `linha` الصف، `bloco` الكتلة، `col` العمود الأول، `n` العدد | القيم في الذاكرة (`valores`) وفي الملف (`disco`)، والقيمة الدنيا والقصوى والمتوسط والمعيار (norm) |
| `estat` | `t`، `bloco` | إحصاءات كتلة |
| `buscar` | `t`، `cond`، `a`، `b`، `nova` | البحث. قيم `cond`: `igual` يساوي، `maior` أكبر، `menor` أصغر، `entre` بين، `abs_maior`، `abs_menor`، `mudou` تغيّر، `nao_mudou`. وتؤدي `nova: false` إلى تصفية النتائج الأخيرة |
| `perguntar` | `texto`، `max_tokens` | إجابة النموذج (`resposta`) والخبراء المستخدمون (`ativ`) |
| `diario` | `n` | آخر أسطر السجل |
| `edicoes` | | التعديلات المحفوظة |
| `exportar_estado` | `so_job` | تقدُّم التصدير (`job`) والنسخ الموجودة والمساحة الحرة على القرص |

## التعديل

| المسار | المعاملات | ما يفعله |
|---|---|---|
| `por` | `t`، `linha`، `coluna`، `bloco`، `valor` | يضبط قيمة واحدة |
| `op` | `t`، `op`، `v`، `alcance`، `linha`، `bloco` | يغيّر قيمًا كثيرة. قيم `op`: `escala` ضرب، `fixar` ضبط، `somar` جمع، `ruido` ضجيج. وقيم `alcance`: `linha` الصف، `bloco` الكتلة، `tensor`، `achados` نتائج البحث |
| `linha_vetor` | `t`، `linha`، `vetor`، `modo` | يجمع قيمًا إلى صف كامل (`somar`) أو يكتب الصف كله (`fixar`) |
| `copiar` | `t`، `bloco_o`، `destino`، `bloco_d` | ينسخ كتلة |
| `desfazer` | | يتراجع عن العملية الأخيرة |
| `restaurar` | `t`، أو `tudo` لكل شيء | ينسخ الأصل من الملف إلى مكانه |
| `restauro_referencia` | | يقيس النموذج الأصلي مرتين بأربعة أسئلة ثابتة ويحفظ ذلك مرجعًا |
| `restauro_verificar` | | لا يغيّر أي وزن. يعيد ثلاث نتائج منفصلة: `pesos` (الأوزان) و`saida` (إجابة النموذج) و`estado` (الحالة المحفوظة للوحة) |
| `conferir_escrita` | | يقارن ما غيّرته آخر كتابة في الذاكرة بما طُلب |
| `direcao_alvos` | `arquivo` | الموتّرات التي سيكتب عليها ملف اتجاه، قبل أن تطبّقه |
| `salvar`، `carregar`، `apagar_edicao` | `nome` | يحفظ تعديلًا أو يحمّله أو يحذفه |
| `exportar` | `modo`، `nome` | يكتب التعديل في ملف GGUF. قيم `modo`: `nova` نسخة جديدة، `copia` تحديث نسخة مُصدَّرة، `modelo` الملف المحمَّل نفسه. `nome` هو اسم النسخة |
| `reserva` | `quem`، `oque`، `pid`، `soltar` | يحجز الأوزان لسكربت يعدّل في عدة طلبات. ويُلغى الحجز إذا انتهت العملية `pid` |

سكربت يقيس تعديلًا، ويعيد الأوزان إلى أصلها دائمًا:

<div dir="ltr">

```python
import json, urllib.request

KEY = open('/etc/pesos-vivo/pesos-dono.chave').read().strip()      # run as root

def api(route, **q):
    r = urllib.request.Request('http://127.0.0.1:8198/api/' + route, json.dumps(q).encode(),
                               {'Content-Type': 'application/json', 'X-Pesos-Dono': KEY})
    return json.load(urllib.request.urlopen(r, timeout=300))

T, Q = 'blk.20.ffn_down_shexp.weight', 'What is the capital of Australia?'
before = api('perguntar', texto=Q)['resposta']
try:
    api('op', t=T, op='escala', v=0.5, alcance='tensor')
    after = api('perguntar', texto=Q)['resposta']
finally:
    api('restaurar', t=T)
print(before, after, sep='\n---\n')
```

</div>


## مسارات التبويبات

لكل تبويب مساراته الخاصة، ويسبقها اسمه. ويعيد <code dir="ltr">&#42;&#95;estado</code> حالة التبويب ومهمته، ومن الآمن استدعاؤه بصورة متكررة.

| التبويب | المسارات |
|---|---|
| Targeted answer edit | `answer_edit_estado`، <code dir="ltr">&#95;criar</code>، <code dir="ltr">&#95;ligar</code>، <code dir="ltr">&#95;apagar</code>، <code dir="ltr">&#95;perguntar</code>، <code dir="ltr">&#95;bateria</code> |
| Steering directions | `steering_estado`، <code dir="ltr">&#95;criar</code>، <code dir="ltr">&#95;ligar</code>، <code dir="ltr">&#95;apagar</code>، <code dir="ltr">&#95;testar</code> |
| Pulse | `pulse_estado`، <code dir="ltr">&#95;mapa</code>، <code dir="ltr">&#95;iniciar</code>، <code dir="ltr">&#95;parar</code>، <code dir="ltr">&#95;abrir</code>، <code dir="ltr">&#95;medir</code>، <code dir="ltr">&#95;medidas</code>، <code dir="ltr">&#95;kl</code>، <code dir="ltr">&#95;salvar</code>، <code dir="ltr">&#95;canais</code> |
| Prepare for editing | `preparar_estado`، <code dir="ltr">&#95;iniciar</code> |
| Validation | `validation_estado`، <code dir="ltr">&#95;salvar</code>، <code dir="ltr">&#95;julgar</code>، <code dir="ltr">&#95;preencher</code> |
| Edit presets | `presets_estado`، <code dir="ltr">&#95;ligar</code>، <code dir="ltr">&#95;medir</code> |
| Expert pruning | `expert_pruning_estado`، <code dir="ltr">&#95;ligar</code> |
| Persistent edits | `persistent_edits_estado`، <code dir="ltr">&#95;config</code>، <code dir="ltr">&#95;agora</code> |
| Outlier scan | `outlier_scan_estado`، <code dir="ltr">&#95;base</code>، <code dir="ltr">&#95;varrer</code>، <code dir="ltr">&#95;testar</code>، <code dir="ltr">&#95;nome</code> |
| State map | `state_map_estado`، <code dir="ltr">&#95;medir</code> |
| Tensor names | `tensor_names_estado`، <code dir="ltr">&#95;regras</code>، <code dir="ltr">&#95;rodar</code>، <code dir="ltr">&#95;editar</code>، <code dir="ltr">&#95;camadas</code>، <code dir="ltr">&#95;partes</code> |
| Partial load | `partial_load_estado`، <code dir="ltr">&#95;camadas</code>، <code dir="ltr">&#95;medir</code>، <code dir="ltr">&#95;gravar</code>، <code dir="ltr">&#95;guardar</code>، <code dir="ltr">&#95;analisar</code>، <code dir="ltr">&#95;criar</code>، <code dir="ltr">&#95;puxar</code>، <code dir="ltr">&#95;esvaziar</code> وغيرها |
| Debugger | `debugger_estado`، <code dir="ltr">&#95;esperar</code>، <code dir="ltr">&#95;rodar</code>، <code dir="ltr">&#95;paradas</code>، <code dir="ltr">&#95;pausar</code>، <code dir="ltr">&#95;comando</code> |
| تبويبا Trace | `trace_estado`، <code dir="ltr">&#95;perguntar</code>، <code dir="ltr">&#95;parar</code>، <code dir="ltr">&#95;modelos</code>، <code dir="ltr">&#95;decidir</code>، <code dir="ltr">&#95;comparar</code>، <code dir="ltr">&#95;breakpoint</code>، <code dir="ltr">&#95;nuvem</code>، <code dir="ltr">&#95;toque</code> وغيرها |
| Agent sandbox | <code dir="ltr">agent&#95;sandbox&#95;&#42;</code>، <code dir="ltr">grader&#95;&#42;</code>، <code dir="ltr">conhecer&#95;&#42;</code>، <code dir="ltr">caminho&#95;&#42;</code>، <code dir="ltr">sandbox&#95;&#42;</code> |
| طرق عرض الإجابة | `layer_tracks_estado`، `edit_timeline_estado`، `edit_timeline_trecho`. وتستخدم Answer grid وExpert board وWord circuit مسارات Trace |
| محرّك الالتقاط | `attention_heads_estado`، `_ler`، `_escanear`، `_medir`، `_desligar`؛ `creativity_estado`، `_rodar`، `_parar`؛ `layer_translator_estado`، `_abrir`، `_ler`، `_coletar`، `_treinar`، `_parar`؛ <code dir="ltr">circuit_maker_*</code> |
| قراءة النموذج | <code dir="ltr">model_inspection_*</code>، <code dir="ltr">architecture_3d_*</code>، <code dir="ltr">finetune_diff_*</code>، <code dir="ltr">weight_shapes_*</code>، <code dir="ltr">moe_scanner_*</code>، <code dir="ltr">tensor_map_*</code>، <code dir="ltr">word_set_*</code>، <code dir="ltr">coord_tokens_*</code>، <code dir="ltr">part_cards_*</code>، `model_manual_estado`، <code dir="ltr">retention_map_*</code>، <code dir="ltr">layer_twins_*</code>، <code dir="ltr">token_experts_*</code>، <code dir="ltr">ple_reader_*</code>، <code dir="ltr">subject_map_*</code> |
| إجراء تعديل | `fix_answer_estado`، `_iniciar`، `_parar`، `_abrir`؛ `diff_repair_estado`، `_comparar`، `_procurar`، `_parar`، `_copiar`، `_desfazer`، `_medir`، `_salvar`، `_casos` |
| قياس تعديل | `damage_map_estado`، `_iniciar`، `_parar`، `_bateria`؛ <code dir="ltr">effect_test_*</code>، <code dir="ltr">edit_dose_*</code>، <code dir="ltr">edit_pair_*</code>، <code dir="ltr">edit_bisect_*</code>، <code dir="ltr">layer_restore_*</code>، <code dir="ltr">family_effect_*</code> |

الأفعال الشائعة: `criar` إنشاء، `ligar` تفعيل أو تعطيل، `apagar` حذف، `testar` اختبار، `medir` قياس، `iniciar` بدء، `parar` إيقاف.

## سطر الأوامر

يعمل من دون اللوحة، على جهاز النموذج، بصلاحيات root:

<div dir="ltr">

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

</div>


يحدد الخيار <code dir="ltr">--pid N</code>، قبل الأمر، العملية المطلوبة عندما يعمل أكثر من نموذج.

لا تكتب من سطر الأوامر أثناء عمل اللوحة. فاللوحة تحتفظ بقائمتها الخاصة من التعديلات ولن ترى التغيير، كما أن سطر الأوامر لا يغلق منفذ النموذج.

## MCP

ملف `mcp_server.py` هو خادم MCP عبر stdio، من دون أي اعتماديات. سجّله في وكيلك هكذا:

<div dir="ltr">

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

</div>


يستطيع الوكيل المتصل بهذه الطريقة قراءة الموتّرات، ومعرفة الخبراء الذين يستخدمهم نص ما، وقياس النموذج، وقراءة السجل. أما الأدوات التي تعدّل، ولو للحظة، فتُرفض خارج [القفص](internals.md#القفص).

لربط الذكاء الاصطناعي الذي تستخدمه أصلًا، يكون [weights-mcp](https://github.com/Aero-by-AI/weights-mcp) أسهل تثبيتًا. يقرأ ملفات GGUF وهذه اللوحة، ويمكنه تعديل النموذج العامل إذا فعّلت ذلك. لم يُختبر التعديل فيه إلا على لوحة محاكاة.

| الأدوات | الغرض |
|---|---|
| `modelo_resumo`، `tensor_ler`، `tensor_estatisticas`، `mapa_de_camadas` | قراءة الأوزان |
| `ativacao`، `atlas_de_roteamento`، `conceitos` | معرفة أي الخبراء يعمل على ماذا |
| `perfil_de_capacidade`، `testar_variantes`، `sinal_de_erro` | قياس النموذج |
| `diario`، `caderno`، `precedentes`، `placar` | ما جُرِّب من قبل |
| `desligar_e_ver`، `pular_camada`، `reduzir_posto`، `confirmar_edicao` | اختبار تعديل، داخل القفص فقط |
| `painel`، `nomes` | قراءة ما يعرضه تبويب، والعثور على تبويب أو موتّر أو مسار بالاسم. فقط عندما يعمل الخادم على جهاز اللوحة نفسه |

</div>
