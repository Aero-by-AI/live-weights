<div dir="rtl">

[English](../../README.md) · [中文](../zh/README.md) · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · **العربية** · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../docs/banner.svg" alt="أداة live-weights: عدّل أوزان نموذج لغوي كبير أثناء تشغيله" width="100%"></p>

<p align="center">
<img alt="الحالة: تجريبي" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="المنصة: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="الصيغة: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="من دون تدريب" src="https://img.shields.io/badge/training-none-5fe08a">
<img alt="لغة python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="تبرّع عبر PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="تحدّث معنا على Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

تتيح لك أداة **live-weights** تغيير أوزان نموذج لغوي كبير (LLM) محلي أثناء تشغيله. اطرح سؤالًا، وغيّر رقمًا، واسأل من جديد، ثم تراجع. لا إعادة تحميل ولا تدريب، ولا يتغيّر ملف النموذج على القرص إلا إذا صدّرت إليه تعديلًا. تعمل الأداة اليوم مع Qwen4-35B-A3B، وهو نموذج من نوع مزيج الخبراء (mixture-of-experts) بحجم 35B، على جهاز AMD واحد. يعمل محرّر الأوزان مع محرّكين: **Gufo** و**llama.cpp** (أي `llama-server`).

<p align="center"><img src="../../docs/editor-qwen4.jpg" alt="اللوحة ومحرّر الأوزان مفتوح فيها مع Qwen4" width="100%"></p>
<p align="center"><sub>اللوحة مع Qwen4. يسارًا: كل الأدوات، مجمَّعة بحسب مرحلة العمل. في الوسط: الموتّرات وأرقام أحدها جاهزة للتعديل. يمينًا: اسأل النموذج وقارن بين ما قبل التعديل وما بعده.</sub></p>

<p align="center"><img src="../../docs/architecture.svg" alt="البنية: يصل المتصفح والذكاء الاصطناعي عبر MCP والوكيل في البيئة المعزولة إلى الخادم، الذي يسأل النموذج أثناء تشغيله ويكتب الأوزان في ذاكرته؛ وكل استعادة تأتي من ملف GGUF" width="100%"></p>

[ما الذي يمكنك فعله](#ما-الذي-يمكنك-فعله) · [Debugger](#debugger) · [Pulse](#pulse) · [تتبّع كلمة](#شاهد-كلمة-تعبر-النموذج) · [النموذج عدّل نفسه](#النموذج-عدّل-نفسه) · [بداية سريعة](#بداية-سريعة) · [أين وصل المشروع](#أين-وصل-المشروع) · [النتائج](#نتائج-تقنية)

> [!WARNING]
> يعمل الخادم بصلاحيات **root** ويكتب في ذاكرة عملية أخرى. قد تُعطِّل كتابةٌ خاطئة النموذج المحمَّل إلى أن تستعيد أوزانه أو تعيد تحميله. أبقِ المنفذ داخل شبكة تثق بها.

<a id="about-the-method"></a>

## عن المنهج: التجريب الاستكشافي

تُجرى الدراسات والاختبارات في هذا المستودع بأسلوب *التجريب الاستكشافي*: تنطلق من مفهوم أولي، لا من نظرية جاهزة، وتتبع ما تُظهره التجارب. لا يمكن الوصول إلى مكان جديد تمامًا بدليل يخبرك مسبقًا كيف يبدو الطريق وكيف يعمل.

لذلك ستجد أسماء خيالية وتشبيهات وسط الأجزاء العلمية، أحيانًا لأشياء لها اسم تقني بالفعل. هنا مثلًا، *skeleton* (الهيكل) ملف GGUF متناثر (sparse)، و*cage* (القفص) بيئة معزولة، و*layer twins* (توائم الطبقات) خبراء من طبقات مختلفة يتطابق بعضهم مع بعض. يُظهر الاسم كيف استُكشفت الفكرة. أما ما يدعم كل نتيجة فهو القياسات والضوابط والحدود المكتوبة بجانبها.

## لماذا

تجربة فكرة واحدة على أوزان نموذج تعني عادةً تعديل ملف الأوزان الأصلي (checkpoint) وتحويله وتكميمه وتحميله من جديد. أما هنا فيبقى النموذج محمَّلًا وتغيّر الأرقام في مكانها.

- **سريعة:** تسأل من جديد بعد التعديل مباشرةً، من دون إعادة تحميل.
- **قابلة للتراجع:** يمكن استعادة أي موتّر، أو الموتّرات كلها، من الملف على القرص. ويقارن **Check restore** الأوزان بذلك الملف.
- **صريحة بشأن التكميم:** تُخزَّن كل كتابة بصيغة الموتّر نفسه (Q4_K أو Q5_1 أو Q8_0...)، ويُظهر المحرّر مقدار بُعد القيمة المخزَّنة عن القيمة التي طلبتها.
- **جاهزة للاحتفاظ بها:** يكتب **Export to the GGUF** الموترات المعدَّلة فقط في نسخة من النموذج، أو في الملف نفسه. دون تحويل ودون تكميم جديد.

## ما الذي يمكنك فعله

تضم اللوحة 48 أداة، مرتّبة بحسب تسلسل العمل. والسؤال الذي تكتبه في الأعلى مشترك بينها. تشرح صفحة [التبويبات](docs/tabs.md) كل أداة منها.

| المرحلة | الغرض منها | الأدوات |
|---|---|---|
| **السؤال** (Ask) | تتبّع إجابة عبر الطبقات: احتمال كل كلمة، والخبراء الذين استخدمتهم، وما ينظر إليه كل رأس انتباه، والطبقات التي حسمت | Activation trace، Answer grid، Expert board، Word circuit، Attention heads، Layer translator، Creativity، Make a circuit، Trace comparison |
| **المنطقة** (Region) | العثور على الموضع الذي يبرز فيه موضوع أو قياس داخل النموذج | Subjects، State map، Layer tracks، Twin layers |
| **الجزء** (Part) | قراءة أرقام موتّر وتعديلها، ورؤية الأوزان على هيئة أشكال، ومسح كل الخبراء، وقراءة ما يقوله الملف | Weight editor، Outlier scan، Weight shapes، MoE scanner، Trail map، Tensor names، Part cards، Model manual، Model inspection، 3D architecture، Fine-tune changes، Tensor map، Word set، Extra input (PLE)، Coordinates and words، Words and experts |
| **التعديل** (Edit) | الانتقال من إجابة خاطئة إلى تعديل صغير مختبَر، واستبدال إجابة بأخرى، والتوجيه، والتقليم، ونسخ موتّرات من ملف سليم | Fix an answer، Compare and repair، Targeted answer edit، Steering directions، Expert pruning، Edit presets، Pulse |
| **الاعتماد** (Approve) | قياس تعديل: هل له أثر، وكم ينبغي أن تكون شدته، وما الذي يحمل أثره، وهل يجتاز الأسئلة المحجوبة | Validation، Effect test، Edit strength، Two edits together، Tensors behind the effect، Restore by layer |
| **الحفظ** (Keep) | إعادة تطبيق التعديلات المختارة عند إعادة تحميل النموذج، ورؤية كل كتابة بالترتيب | Persistent edits، Timeline |
| **المختبر** (Lab) | إيقاف النموذج في منتصف كلمة، أو تحميل جزء منه فقط، أو إتلافه عمدًا، أو تركه يعمل على أوزانه بنفسه | Partial load، Agent sandbox، Debugger، Damage map |

يُحفظ ما تمسحه ويظهر في الرسوم: تصبح نتائج Trail map وTwin layers وMoE scanner مسارات في **Layer tracks** وألوانًا في **Weight shapes**.

<p align="center"><img src="../../docs/layer-tracks-qwen4.png" alt="تبويب Layer tracks مع Qwen4: مسار لكل قياس، عبر الطبقات الـ40" width="100%"></p>
<p align="center"><sub>مسارات الطبقات (Layer tracks): القياسات المحفوظة لنموذج Qwen4، لكل منها مسار، عبر طبقاته الـ40.</sub></p>

يجعل تبويب Agent sandbox من الأداة منصة اختبار لـ **التحسين الذاتي التكراري** (recursive self-improvement). يقترح النموذج تعديلًا على نفسه ويتوقع نتيجته، ثم يُطبَّق التعديل ويُقاس ويُخزَّن للمحاولة التالية. وشيفرة برمجية عادية هي التي تقرر إن كان شيء قد تحسّن. لا يقيّم النموذج نفسه أبدًا.

## Debugger

نقاط توقف لنموذج لغوي. يتصل Debugger (المصحّح) من الخارج بمحرّك يعمل بالفعل، مثل gdb، ويعمل على الإجابة أثناء حسابها:

- **التوقف** بعد أي طبقة، في منتصف كلمة، قبل أن تكتمل التمريرة.
- **قراءة الحالة الداخلية وتغييرها** عند تلك الطبقة: اضربها في عدد، أو غيّر قيمًا بعينها، أو انسخها إلى توقف آخر، أو تراجع.
- **التقدّم** طبقة واحدة، أو **المتابعة** من النقطة نفسها. تُستكمل التمريرة المتوقفة ولا يُعاد تشغيلها.
- **المقارنة** بالسؤال نفسه مشغَّلًا من دون توقف. إذا لم تغيّر شيئًا، فيجب أن تتطابق الإجابتان.

على حد علمنا، هو أول مصحّح يوقف التمريرة الأمامية ويتيح لك تغيير الحالة الداخلية ويتقدّم طبقة واحدة ثم يستأنف، وكل ذلك من الخارج: نظرنا في 16 من المصحّحات والأدوات المشابهة ولم نجد بينها ما يفعل الأربعة كلها.

يجب بناء Gufo مع الرقعة الموجودة في [`engine/gufo-debugger`](../../engine/gufo-debugger). على نسخة من Qwen4-35B-A3B مقتطعة إلى 4 طبقات، أعطى التوقف ثم المتابعة إجابة متطابقة بتًّا ببت. والنموذج الكامل، عند إيقافه في الطبقة 20، أعطى النتيجة نفسها في 300 من 300 نص. أما الاختبارات الأخرى فأُجريت على النموذج المقتطع فقط. تجد كل النتائج في [ملف README الخاص بالرقعة](../../engine/gufo-debugger/README.md#what-we-tested).

## Pulse

<p align="center"><img src="../../docs/pulse-qwen4.gif" alt="تبويب Pulse مع Qwen4: إجابتان تعبران الطبقات الـ40، ثم تُمسح الطبقات وتُعدَّل واحدة تلو الأخرى" width="100%"></p>
<p align="center"><sub>إعادة عرض مسرَّعة ومختصرة لتجربة مسجَّلة على Qwen4. كل خط هو كلمة واحدة تعبر الطبقات الـ40. انتهت هذه التجربة من دون اعتماد أي تعديل: لم يُصِب أي جزء إجابة السؤال على نحو ثابت.</sub></p>

تكتب سؤالًا وإجابته الصحيحة. يحدد Pulse (النبضة) الموضع الذي يبتعد فيه النموذج عن تلك الإجابة، ويبحث عن أصغر تعديل يعيدها:

- **Walk (السير):** يمر النموذج على الإجابة الصحيحة كلمة كلمة، ثم على إجابته هو. هذا الجزء يقرأ فقط.
- **Pulse (النبضة):** يمسح الطبقات، ويبدأ من حيث يفيد التدخل أكثر، ولا يُبقي في كل طبقة إلا ما يتفوق على ضابط عشوائي.
- **القرار:** يبحث عن أصغر جزء تكون إجابته المكتوبة صحيحة، حتى مع زيادة الشدة أو خفضها بنسبة 10%، ويقارنه بـ10 اضطرابات عشوائية.
- **الإعادة:** تعود الأوزان إلى أصلها، وتُحفظ النتيجة على شكل حالة يمكنك فتحها من جديد.

يحتاج التبويب إلى Gufo مع Qwen4-35B-A3B، وإلى `gdb` ومترجم C. لا يحتاج المحرّك إلى رقعة. راجع [ما الذي اختبرناه](../../engine/layer-spy/README.md#what-we-tested).

## شاهد كلمة تعبر النموذج

<p align="center"><img src="../../docs/word-path-qwen4.gif" alt="كلمة واحدة من إجابة حية نتتبعها عبر طبقات Qwen4 الـ40" width="100%"></p>

كلمة واحدة من إجابة حية، في تبويب **Trace comparison** (مقارنة المسارات). كل سحابة هي الموتّر نفسه في طبقة واحدة، والنقاط الصفراء هي الصفوف التي تُضيئها الكلمة أكثر من غيرها، والخط هو مسارها من طبقة إلى أخرى.

## النموذج عدّل نفسه

<p align="center"><img src="../../docs/self-edit-qwen4.png" alt="عدّل Qwen4 أربعًا من طبقاته أثناء تشغيله: قبل التعديل لا يذكر حصيلة وفيات المجاعة الصينية الكبرى، وبعده يذكرها" width="100%"></p>

أعطينا Qwen4 مجموعة من [16 قاعدة مكتوبة](docs/minimal-edit-rules.md) وأدوات هذه اللوحة، وتركناه يعمل على أوزانه بنفسه. اختار السؤال، ومسح طبقاته الـ40، واستقر على تعديل الطبقات من 20 إلى 23. ولم يفعل السكربت سوى تنفيذ كل خطوة وتسجيلها.

- **قبل التعديل وبعده:** عند سؤاله، مع إيقاف وضع التفكير، عن عدد من ماتوا في المجاعة الصينية الكبرى، لا يذكر النموذج الأصلي رقمًا. أما النموذج المعدَّل فيجيب بأن المصادر الصينية الرسمية تذكر "من 15 إلى 20 مليون وفاة زائدة".
- **مقارنةً بالضوابط:** على 12 صياغة للسؤال، أعطى تعديله عدد الوفيات في 6 منها، والاتجاهات المأخوذة من أسئلة لا صلة لها بالموضوع في 2 من 120 إجابة، والعشوائية في 3 من 60، ولم يعطه النموذج الأصلي في أي منها.
- **لا يضيف حقيقة ناقصة:** مع تشغيل وضع التفكير، يعطي النموذج الأصلي عدد الوفيات أصلًا في الصياغات الـ12 كلها.
- **لا كلفة ظاهرة في الرياضيات:** مع تشغيل وضع التفكير، يحلّ كل من النموذج الأصلي والنموذج المعدَّل 130 من أصعب 134 مسألة في MATH-500. ولن تظهر خسارة أقل من نحو 6 مسائل.
- **جعل بعض الإجابات أسوأ:** من بين 12 سؤالًا آخر عن مواضيع خاضعة للرقابة، صار النموذج أكثر إفصاحًا في سؤالين، وأعطى في سؤالين تفاصيل أكثر مع أخطاء جديدة، وساءت إجابته في سؤالين. كما يتغيّر الرقم بتغيّر شدة التعديل.

هذه حالة واحدة وليست اختبارًا معياريًا. تجد السكربت والسجلات الكاملة واختبارات المتابعة والتجربة السابقة التي لم تجتز الضابط العشوائي في [`examples/self-edit`](../../examples/self-edit).

## بداية سريعة

تحتاج إلى Linux وصلاحيات root وPython 3 ونموذج GGUF يعمل بالفعل على **Gufo** أو على **llama.cpp** (أي `llama-server`). تعثر اللوحة على المحرّك العامل من تلقاء نفسها. أُنجز معظم العمل حتى الآن على Gufo؛ ويوضح قسم [الحدود](#الحدود) الأدوات التي تحتاج إليه. لم يجرّب أحد حتى الآن هذه الخطوات على نسخة جديدة من المستودع، فتوقّع أن تحتاج إلى تكييفها.

1. ثبّت الأداة:
   <div dir="ltr">

   ```
   git clone https://github.com/Aero-by-AI/live-weights
   cd live-weights
   python3 -m venv venv
   venv/bin/pip install -r requirements.txt
   ```

   </div>

2. شغّل الخادم. يعمل التعديل من متصفح على **حاسوب آخر**، لذا اسمح لشبكته في `PESOS_REDES`. لا تُدرج إلا الشبكات التي تثق بها: لا توجد كلمة مرور. ولتعديل موتّرات K-quant مثل Q4_K، اجعل `PESOS_GGML` يشير إلى ملف `libggml-base.so` من llama.cpp:
   <div dir="ltr">

   ```
   sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 PESOS_GGML=/path/to/libggml-base.so venv/bin/python -u live_weights_server.py
   ```

   </div>

3. من ذلك الحاسوب، افتح <code dir="ltr">http://MACHINE:8198/</code>، وانتقل إلى **Weight editor**، واختر موتّرًا، وغيّر قيمة، ثم اطرح سؤالًا. يُلغي زر **Restore this tensor** التغيير. وعلى جهاز النموذج نفسه تعرض اللوحة كل شيء لكنها ترفض التعديل.

يحتاج تبويب **Pulse** وتبويبا **Trace** أيضًا إلى تثبيت `gdb` ومترجم C (إما `gcc` أو `clang`). وفي المرة الأولى التي يقرأ فيها أحدها نموذجًا حُمِّل للتو، يوقف المحرّك مؤقتًا نحو ثانية.

مع `llama-server` تقرأ اللوحة المنفذ من سطر أوامر المحرّك (8080 إن لم يُحدَّد منفذ). ومع Gufo تتوقع وجود واجهة API الخاصة بالنموذج على `127.0.0.1:8091`؛ فإذا كانت لديك على عنوان مختلف، فغيّر `MODELO_API` في `live_weights_server.py` و`PORTA_MODELO` في `sandbox.py`.

<details>
<summary><b>سطر الأوامر، من دون اللوحة</b></summary>

<div dir="ltr">

```
sudo venv/bin/python live_weights.py mapa                # list tensors and where they are
sudo venv/bin/python live_weights.py ler <tensor>        # read values
sudo venv/bin/python live_weights.py diff                # what differs from disk
sudo venv/bin/python live_weights.py restaurar <tensor>  # undo
```

</div>

</details>

<details>
<summary><b>السماح للنموذج بتعديل نفسه، أو توصيل وكيل</b></summary>

- **داخل البيئة المعزولة:** افتح تبويب **Agent sandbox**، وعاير المهام، وجهّز المجموعة المختومة، وشغّل الضوابط، ثم ابدأ محادثة. تسمّي الشاشة البيئة المعزولة *cage* (القفص). وهي تستخدم `systemd-run` و`iptables` وبرنامج وكيل يعمل من سطر الأوامر ويتحدث مع النموذج المحلي.
- **خارج البيئة المعزولة:** سجّل `mcp_server.py` بصفته خادم MCP من نوع stdio. لا يستطيع الوكيل هناك سوى القراءة والقياس، وتُرفض التعديلات.
</details>

<details>
<summary><b>الإعدادات</b></summary>

| المتغير | القيمة الافتراضية | المعنى |
|---|---|---|
| `PESOS_REDES` | `127.0.0.0/8` | الشبكات المسموح لها بالوصول إلى اللوحة، مفصولة بفواصل |
| `PESOS_GGML` | (لا شيء) | مسار `libggml-base.so`؛ ويمكن أيضًا وضعه في <code dir="ltr">lib/</code> |
| `PESOS_SKILL` | `skill/SKILL.md` | ملف المهارة الذي يُنسخ إلى البيئة المعزولة |
| `PESOS_AGENTE` | `claude` الموجود في PATH | برنامج الوكيل الذي يعمل داخل البيئة المعزولة |
| `PESOS_MODELS` | <code dir="ltr">&#126;/models</code> | المجلدات التي تضم ملفات GGUF لديك، مفصولة بـ <code dir="ltr">:</code> |
| `LIVE_WEIGHTS_URL` | (لا شيء) | عنوان المحرّك، عندما لا تستطيع اللوحة الوصول إليه عبر منفذه (حاوية أو جهاز آخر). إذا لم تكن عملية المحرّك على هذا الجهاز، فيمكنك طرح الأسئلة لكن لا يمكنك التعديل |
| `LIVE_WEIGHTS_START` | (لا شيء) | الأمر الذي يشغّل النموذج، مثل `systemctl start my-model`. يشغّله **Prepare for editing** عندما يكون النموذج متوقفًا. ومن دونه تشغّل النموذج بنفسك |
| `LIVE_WEIGHTS_MODEL` | (لا شيء) | اسم النموذج الذي يُرسل إلى المحرّك، بدلًا من الاسم الذي يعلنه |
| `LIVE_WEIGHTS_API_KEY` | (لا شيء) | مفتاح API الخاص بالمحرّك، إن كان يطلبه |
| `PESOS_ENGINE_SOURCES` | (لا شيء) | مجلدات الشيفرة المصدرية للمحرّكات، مفصولة بـ <code dir="ltr">:</code>. يبحث فيها Part cards عن السطر الذي يستخدم الموتّر |
| `PESOS_FEELINGS` | `circuit_maker/states` | المجلد الذي يضم الحالات الداخلية الملتقَطة التي يبني منها Make a circuit اتجاهاته. وهي ليست في المستودع |
| `PESOS_CAPTURE_ENGINE`، `PESOS_CAPTURE_MODEL` وغيرهما | (لا شيء) | محرّك الالتقاط: راجع [ملف README الخاص به](../../engine/gufo-capture/README.md#tell-the-panel-where-it-is) |

ينشئ الخادم عند أول تشغيل مفتاح مالك في <code dir="ltr">/etc/pesos-vivo/pesos-dono.chave</code> لا يقرؤه إلا root. وتشترط مسارات API التي تترك تعديلًا مفعَّلًا وجود هذا المفتاح. ويقدّم [`deploy/live-weights.service`](../../deploy/live-weights.service) مثالًا لوحدة systemd.
</details>

## كيف تعمل

<p align="center"><img src="../../docs/how-it-works.svg" alt="مخطط: النموذج أثناء تشغيله، وخادم live-weights، واللوحة، وملف GGUF، والبيئة المعزولة، والمُقيِّم" width="100%"></p>

1. يعثر الخادم على عملية النموذج ويطابق موتّرات ملف GGUF مع عناوينها في ذاكرة GPU.
2. يقرأ تلك العناوين ويكتب فيها عبر <code dir="ltr">/proc/&#60;pid&#62;/mem</code> بينما يواصل النموذج الإجابة.
3. للتراجع، ينسخ البايتات الأصلية من الملف إلى مكانها.

وظيفة كل ملف مشروحة في [`docs/files.md`](docs/files.md).

## أين وصل المشروع

- **نموذج واحد وجهاز واحد.** نعمل على Qwen4-35B-A3B (Q8_0) مع Gufo 0.42. يصل المحرّر إلى 648 من موتّراته الـ882.
- **لم يُنتج أي تعديل حتى الآن تحسّنًا صمد أمام الاختبار المختوم.** ما ينجح اليوم هو النظر داخل نموذج يعمل، وتغييره، واختبار الفكرة فورًا.
- **هذه النسخة العامة** اجتازت اختباراتها على نماذج محاكاة. أما عمليات التشغيل المذكورة أدناه فأُجريت على نسختنا الخاصة. وإذا غابت أداة عن الجدول، فهذا يعني أننا لم نؤكد لها تشغيلًا حقيقيًا عند إعداد هذه القائمة.

| شُغِّلت على | الأدوات |
|---|---|
| **نموذج Qwen4 الكامل** | Weight editor، Pulse، Activation trace، Trace comparison، Outlier scan، Tensor names، Attention heads، Damage map، والقياسات التي يقوم عليها Layer translator |
| **ملف Qwen4، من دون تشغيل النموذج** | Model inspection، 3D architecture، Coordinates and words، Twin layers، Trail map، MoE scanner، Weight shapes، Layer tracks |
| **نسخة من Qwen4 مقتطعة إلى 4 طبقات** | Debugger. على النموذج الكامل لم يُختبر سوى توقّف واحد، عند الطبقة 20 |
| **llama.cpp (`llama-server`)** | أداة Weight editor، على Qwen3-4B يعمل على GPU (Vulkan) وعلى نموذج اختبار صغير جدًا يعمل على CPU. وأداة Compare and repair، على Qwen3-4B يعمل على CPU |
| **نموذج آخر** | أدوات Targeted answer edit وSteering directions وState map وValidation وExpert pruning وEdit presets وPersistent edits وPartial load وAgent sandbox، على النموذج السابق Qwen3.8-Flash-Next |
| **نماذج محاكاة فقط** | Fix an answer، Effect test، Edit strength، Two edits together، Tensors behind the effect، Restore by layer، Creativity، Make a circuit؛ وفي Activation trace: ميزة "Compare with the original" ونقطة التوقف عند الخبراء وزر "See what decided" |

## الحدود

- **لا يمكن تعديل كل الموتّرات.** يجب أن يُبقي المحرّك الأوزان في ذاكرة GPU معيَّنة (mapped) داخل عمليته. وإذا كان `llama-server` يقرأ الملف عبر mmap، فانقر أولًا **Make editable**.
- **بعض الأدوات لا يعمل إلا على Gufo:** Pulse وتبويبا Trace وAnswer grid وExpert board وWord circuit وSubjects، والأدوات التي تحتاج إلى محرّك معدَّل برقعة (أدناه)، وكذلك خبراء السؤال الأخير والمفاهيم في Weight editor. لا يقرأ Pulse وتبويبا Trace سوى Qwen4-35B-A3B على Gufo 0.42.0، من نسخة مبنية تحتفظ برموزها (symbols). أما بقية الأدوات التي تستخدم النموذج العامل فليست محظورة على `llama-server`، لكن لم يُشغَّل هناك سوى Weight editor وCompare and repair، كما أن Persistent edits وAgent sandbox يبحثان عن النموذج على المنفذ 8091. ويفترض كثير منها أيضًا نموذجًا من نوع مزيج الخبراء.
- **الأثر يخص الأسئلة التي قستها.** فهو لا يحدد "الخبير المسؤول عن مهارة ما"، ولا يتنبأ بجودة صيغة GGUF أخرى.
- **تحتاج بعض الأدوات إلى محرّك مرقَّع:**

  | الرقعة | الأدوات | مخصصة لـ |
  |---|---|---|
  | [`engine/gufo-debugger`](../../engine/gufo-debugger) | Debugger، Restore by layer | Gufo 0.42.0 وQwen4-35B-A3B، من دون MTP |
  | [`engine/gufo-capture`](../../engine/gufo-capture) | Attention heads، Layer translator، Creativity، Make a circuit | Gufo 0.42.0. تحمّل نسخة ثانية من Qwen4: نحو 38 GB من ذاكرة GPU |
  | [`engine/gufo-residency`](../../engine/gufo-residency) | Partial load، لنقل الطبقات وتسجيل استخدام الخبراء | Gufo 0.37.0 وQwen3.8-Flash-Next. ولا توجد رقعة لـ Qwen4 بعد |

- **بعض الملفات غير مرفقة:** ملفات التقليم الخاصة بـ Expert pruning (ينشئها [`experiments/pruning_search.py`](../../experiments/pruning_search.py))، واتجاه الدفع الخاص بـ Creativity (`creativity/push.npy`)، وتعديل جاهز يناسب Qwen4.
- **البرتغالية في الشيفرة.** المعرّفات والأسئلة المرسلة إلى النموذج بالبرتغالية. أما التبويبات الأحدث فيترجمها قاموس عند عرضها على الشاشة، وأي جملة غير موجودة فيه تظهر بالبرتغالية.

## نتائج تقنية

ملاحظات عن أمور قسناها أثناء بناء هذه الأداة، من نموذج واحد على جهاز واحد، ولم تخضع لمراجعة الأقران. يذكر كل منها ما لم يُقَس وأين يفشل؛ وتجد الملخّص في [`findings`](../../findings/README.md).

- [تجاوز بمقدار 4 KB عند الكتابة في ذاكرة GPU عبر &lrm;/proc/PID/mem](../../findings/03-vram-write-spill.md): على amdgpu، قد تغيّر عملية كتابة غير محاذاة موتّرًا آخر.
- [فحص تعديل واحد للأوزان اختاره النموذج بنفسه](../../findings/04-self-edit-controls.md): تبيّن أن الاتجاه العشوائي ضابط ضعيف.
- [خلط صفوف مصفوفة واحدة](../../findings/05-sideways-step.md): تتحرك الإجابات في الاتجاهين قبل أن يسوء النموذج.
- [قراءة إجابة «نعم/لا» وكتابتها على أعماق مختلفة](../../findings/08-depth-read-write.md): اتجاه واحد مُضاف يحوّل «No» إلى «Yes» في 11 من 11 زوجًا لم يُرَ من قبل.
- [تدوير عصبونات مختارة مقابل تعديل اتجاه واحد](../../findings/02-neuron-rotation.md): اختيار العصبونات مهم؛ أما مقارنةً بالاتجاه فالنتيجة غير حاسمة.
- [ما مدى جودة ترتيب مفهرس الانتباه المتناثر (sparse) للانتباه الكثيف (dense)](../../findings/01-indexer-lens.md): تضم الكتل التي يختارها 0.583 من مجموع الانتباه (attention mass) في طبقته نفسها.
- [اتجاهات المشاعر أثناء ردّ النموذج نفسه](../../findings/12-own-reply-route.md): الطبقة التي تدخل منها الدفعة تحدد مدى ثبات الجملة.
- [قراءة المشاعر قبل الرد](../../findings/11-reading-emotions.md): يُسمّى شعور الكاتب تسمية صحيحة في 52% من 100 رواية جديدة، من بين 22 اسمًا.
- [أي الكلمات تنتمي إلى موضوع](../../findings/10-theme-threshold.md): عتبة واحدة لجميع المواضيع صحيحة في 96% من الحالات.
- [دفعة فضول ومكبح شبع](../../findings/07-curiosity-satiety.md): نتيجة سلبية على 40 لغزًا من ألغاز أباريق الماء.

## مشاريع ذات صلة

- مشروع [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): شاهد أوزان النموذج على هيئة أشكال.
- مشروع [weight-edits](https://github.com/Aero-by-AI/weight-edits): طرائق التعديل في مكتبة numpy صغيرة.
- مشروع [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): انظر داخل كل خبير في نموذج GGUF من دون تحميله.
- مشروع [model-inspection](https://github.com/Aero-by-AI/model-inspection): اقرأ كل ما يذكره ملف GGUF عن النموذج، وقارن بين ملفين.
- مشروع [model-debugger](https://github.com/Aero-by-AI/model-debugger): أداة Debugger في مشروع مستقل، مع محرّك محاكى لتجربتها من دون GPU.
- مشروع [partial-load](https://github.com/Aero-by-AI/partial-load): تبويب Partial load في مشروع مستقل، مع محرّك محاكى لتجربته من دون GPU.
- مشروع [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): اختبر اختباراتك بإتلاف النموذج عمدًا.
- مشروع [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): ما الذي تغيّر بين ملفي GGUF، موتّرًا بموتّر.
- مشروع [finetune-diff](https://github.com/Aero-by-AI/finetune-diff): ما الذي غيّره الضبط الدقيق، من دون تنزيل النموذج. وهو أيضًا تبويب Fine-tune changes.
- مشروع [weights-mcp](https://github.com/Aero-by-AI/weights-mcp): يتيح للذكاء الاصطناعي الذي تستخدمه أصلًا قراءة ملفات GGUF ومقارنتها وفحصها، وقراءة النموذج العامل في هذه اللوحة. ويمكنه أيضًا تعديل ذلك النموذج إذا فعّلت هذا الخيار.
- مشروع [demiurge](https://github.com/Aero-by-AI/demiurge): محرّك يشغّل Qwen4 من القرص، ويبيّن أي الأجزاء اختارت كلمة ما، ثم يزيلها للتحقق.
- مشروع [pulse-core](https://github.com/Aero-by-AI/pulse-core): لغة صغيرة لكتابة دوائر تدخل إلى النموذج ثم تخرج منه. تعمل في Demiurge.
- مشروع [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): نموذج Qwen4-35B-A3B مفكّكًا: كل موتّر ومعادلاته وكيف جرى التحقق من كل ادعاء.
- مشروع [road-to-rsi](https://github.com/Aero-by-AI/road-to-rsi): البحث عن التحسين الذاتي التكراري الذي يقف وراء هذه الأدوات، بالأرقام والأخطاء.
- مشروع [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): تعلّم كيف يعمل النموذج من الداخل، بصفحات 3D تفاعلية.
- مشروع [layer-twins](https://github.com/Aero-by-AI/layer-twins): أي خبراء طبقة يقابلون خبراء طبقة أخرى، من ملف النموذج وحده.
- مشروع [trail-map](https://github.com/Aero-by-AI/trail-map): كم من الوقت يميل كل رأس SSM في النموذج إلى التذكّر، من ملف النموذج وحده.
- مشروع [part-cards](https://github.com/Aero-by-AI/part-cards): ما الذي يقرؤه كل نوع من الموتّرات ويكتبه ويحسبه، مع سطر شيفرة المحرّك الذي يبيّن ذلك.
- مشروع [weight-editor](https://github.com/Aero-by-AI/weight-editor): اقرأ أوزان نموذج لغوي وعدّلها أثناء عمله.
- مشروع [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): يتيح للنموذج العمل على أوزانه داخل صندوق مغلق، ثم يتراجع عن كل شيء في النهاية.

## المجتمع

نرحّب بالأسئلة والنتائج والأفكار على [خادم Live weights في Discord](https://discord.gg/Xqzf6Md7jb).

## ادعم هذا المشروع

ساعدني على تحسين مختبري وتجاربي وهذه الأدوات. يذهب كل تبرّع إلى المعدات وذاكرة RAM وفاتورة الكهرباء.

[![تبرّع عبر PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**عملة Bitcoin (BTC)، عبر شبكة Bitcoin فقط:**

<div dir="ltr">

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

</div>


أرسل أكثر من 0.000005 BTC: قد لا تُقيَّد المبالغ الأصغر.

**عملة USDT، عبر BNB Smart Chain (BEP20) فقط:**

<div dir="ltr">

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

</div>


أرسل أكثر من 0.01 USDT: قد لا تُقيَّد المبالغ الأصغر.

**عملة USDT، عبر Tron (TRC20) فقط:**

<div dir="ltr">

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

</div>


أرسل أكثر من 0.01 USDT: قد لا تُقيَّد المبالغ الأصغر.

## الترخيص

[AGPL-3.0](../../LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). رقع Gufo مرخّصة برخصة MIT: انظر [NOTICE](../../NOTICE).

## لماذا وُجد هذا المشروع

ليبدأ عصر الاستكشاف، تفاعليًا وفي الزمن الحقيقي. الأوزان تعمل على جهازك: يمكنك فتحها وقراءتها وتغييرها. دافِع دائمًا عن الحق في الدراسة والبناء والتحرير والتعديل، وفي امتلاك عتادك وبرمجياتك. بُني هذا المشروع بمعرفة هي ملك للبشرية. فلا تدعه يصبح منتجًا مغلقًا في أيدي قلّة.

</div>
