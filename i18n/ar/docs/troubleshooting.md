<div dir="rtl">

[English](../../../docs/troubleshooting.md) · [中文](../../zh/docs/troubleshooting.md) · [हिन्दी](../../hi/docs/troubleshooting.md) · [Español](../../es/docs/troubleshooting.md) · **العربية** · [Hrvatski](../../hr/docs/troubleshooting.md) · [Български](../../bg/docs/troubleshooting.md) · [Italiano](../../it/docs/troubleshooting.md) · [Deutsch](../../de/docs/troubleshooting.md)

# حل المشكلات

العودة إلى [التوثيق](README.md).

## التشغيل والاتصال

| ما تراه | السبب | ما عليك فعله |
|---|---|---|
| <code dir="ltr">Run with sudo.</code> | قراءة عملية أخرى تحتاج إلى root | شغّل الخادم باستخدام `sudo` |
| `No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found` | لم يُعثر على عملية `gufo serve` أو `llama-server` قيد التشغيل يمكن الوصول إلى أوزانها | حمّل النموذج أولًا. وفي سطر الأوامر، يشير <code dir="ltr">--pid N</code> إلى عملية بعينها |
| `Process N has no --model on its command line` | يُقرأ مسار النموذج من هناك | شغّل المحرّك مع <code dir="ltr">--model PATH</code> |
| `local network only` | عنوانك ليس ضمن `PESOS_REDES` | أضف شبكتك وأعد تشغيل الخادم |
| `This operation is owner-only` | أنت على جهاز النموذج نفسه، أو داخل نفق SSH إليه | افتح اللوحة [من حاسوب آخر](getting-started.md#من-يستطيع-التعديل)، أو أرسل [مفتاح المالك](api.md#من-يحق-له-استدعاء-ماذا) |
| عدد الموتّرات أقل من المتوقع بعد التحميل مباشرة | كان النموذج لا يزال قيد التحميل | انتظر ثم انقر **Refresh** |

## التعديل

| ما تراه | السبب | ما عليك فعله |
|---|---|---|
| <code dir="ltr">&#34;X&#34; was not found: it lives on the CPU or is a small tensor...</code> | لا يحتفظ المحرّك بنسخة مباشرة من ذلك الموتّر على GPU | لا يمكن تعديله. اختر غيره |
| `Type X cannot be read as numbers here yet` | تحتاج تلك الصيغة إلى أداة التكميم من llama.cpp | اضبط `PESOS_GGML` على `libggml-base.so` |
| `This llama.cpp uses the GGUF file straight from memory (mmap), read-only` | قد تغيّر الكتابة هناك الملف نفسه | انقر **Make editable** |
| `Part X is already edited by Y` | يملك تبويب آخر تلك الصفوف | افعل ما تقوله الرسالة، وهو عادةً إيقاف التعديل في ذلك التبويب |
| `The model is answering another client` | لم ينتهِ أحد الطلبات خلال 90 ثانية، فلم يُكتب شيء | أوقف البرنامج الآخر أو أعد المحاولة لاحقًا |
| <code dir="ltr">Could not close the model port &#40;iptables&#41;</code> | الأداة `iptables` غير موجودة أو غير مسموح بها | ثبّتها. لم يُكتب شيء |
| <code dir="ltr">&#34;X&#34; touched more than 256 MB and keeps no undo</code> | كانت العملية أكبر من أن تُحفظ نسخة منها | استخدم **Restore** |
| `This edit belongs to model X` | لا تناسب التعديلات المحفوظة إلا النموذج الذي أُجريت عليه | حمّل ذلك النموذج |
| لا تتغير الإجابة | قد يكون التعديل صغيرًا جدًا، أو يستخدم المحرّك نسخته الخاصة من ذلك الموتّر | تحقق من القيمة في **Numbers**. مع `llama-server` على CPU، شغّله مع <code dir="ltr">--no-repack</code> |

## لا تستطيع البرامج الأخرى الوصول إلى النموذج

يكون المنفذ مغلقًا ما دام أي وزن مختلفًا عن الملف.

1. انظر إلى عدد الموتّرات المعدَّلة في الشريط العلوي. انقر **Restore all**.
2. إذا كان هناك مفتاح مشغَّل في أحد التبويبات، فأوقفه.
3. إذا توقف الخادم والمنفذ مغلق، فشغّله من جديد وافتح اللوحة: يُفتح المنفذ بمجرد أن تطابق الأوزان الملف.
4. إذا تعذّر تشغيل الخادم، فاعرض القاعدة باستخدام `sudo iptables -S OUTPUT | grep pesos-janela`. أعد تحميل النموذج أولًا حتى لا يبقى أي تعديل، ثم احذف تلك القاعدة.

## يجيب النموذج بكلام بلا معنى

كان التعديل أشد من اللازم أو في موضع حساس. يعيد **Restore all** النموذج إلى أصله. وإذا لم تستجب اللوحة، فأعد تحميل النموذج.

## قراءة الطبقات والخبراء

| ما تراه | السبب | ما عليك فعله |
|---|---|---|
| `install gdb` أو `gdb could not attach to the engine` | يعثر `gdb` على العناوين، مرة لكل تحميل | ثبّته. وتأكد من عدم اتصال أي مصحّح آخر بالمحرّك |
| `install a C compiler` | يُبنى راصد الطبقات عند أول استخدام | ثبّت `gcc` أو `clang` |
| `this engine has no qwen4exp model family, or its symbols were stripped` | لا يعرف Pulse وتبويبا Trace سوى Qwen4 على Gufo | استخدم ذلك النموذج، ونسخة Gufo مبنية مع رموزها (symbols) |
| `another program keeps using the model` | لا تُحتسب القراءة إلا إذا كانت وحدها | أوقف البرنامج الآخر |
| <code dir="ltr">Before any edit the answer already has &#34;X&#34;</code> | تظهر إحدى كلماتك الصحيحة في الإجابة الأصلية | اختر كلمات لا ترد إلا في إجابة صحيحة |
| <code dir="ltr">The reader could not read the layers in this answer&#59; try another question.</code> | يجب التقاط كل طبقات الكلمة أثناء عمل المحرّك، ولم يحدث ذلك هذه المرة | جرّب سؤالًا آخر |
| <code dir="ltr">This tensor has not been drawn yet.</code> | يرسم Trace comparison في الخلفية | انتظر ثم انظر من جديد |
| `No tensor is edited now` | لا يوجد ما يُقارن بالأصل | أجرِ تعديلًا أولًا |
| `The running model cannot stop at a layer` | يحتاج Debugger إلى المحرّك المرقَّع | راجع [ملف README الخاص به](../../../engine/gufo-debugger/README.md) |
| `Stopping does not work with MTP drafting on` | | شغّل المحرّك من دون MTP |

هل واجهت شيئًا آخر؟ افتح [بلاغًا (issue)](https://github.com/Aero-by-AI/live-weights/issues) واذكر فيه الرسالة وإصدار المحرّك واسم ملف النموذج.

</div>
