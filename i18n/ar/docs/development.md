<div dir="rtl">

[English](../../../docs/development.md) · [中文](../../zh/docs/development.md) · [हिन्दी](../../hi/docs/development.md) · [Español](../../es/docs/development.md) · **العربية** · [Hrvatski](../../hr/docs/development.md) · [Български](../../bg/docs/development.md) · [Italiano](../../it/docs/development.md) · [Deutsch](../../de/docs/development.md)

# تغيير الشيفرة

العودة إلى [التوثيق](README.md). تسرد صفحة [وظيفة كل ملف](files.md) الملفات كلها.

لا توجد خطوة بناء ولا إطار عمل: فقط Python مع `numpy` و`gguf`، وملف HTML واحد. الشاشات والرسائل بالإنجليزية، والأسماء في الشيفرة بالبرتغالية.

## تشغيل الاختبارات

<div dir="ltr">

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

</div>


تحتاج الاختبارات إلى Linux، لكنها لا تحتاج إلى نموذج ولا GPU ولا root. فهي تعمل على نماذج مصطنعة وذاكرة محاكاة.

ولتجربة Debugger من دون GPU، استخدم [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py).

## تعديل صفحة

كل صفحة هي قسم من `panel.html`، تحت <code dir="ltr">&#60;&#33;-- &#61;&#61;&#61;&#61;&#61; TAB name &#40;was name.html&#41; &#61;&#61;&#61;&#61;&#61; --&#62;</code>. يقرأ الخادم الملف من جديد عندما يتغير، لذا يكفي أن تعيد تحميل الصفحة. أما تغيير ملفات Python فيتطلب إعادة تشغيل الخادم؛ يحتفظ النموذج بتعديلاته، لكن **Undo** يفقد سجله.

## إضافة تبويب

1. **في `tabs.py`:** قسم بالترويسة <code dir="ltr">&#35; &#61;&#61;&#61;&#61;&#61; mytab &#40;was mytab.py&#41; &#61;&#61;&#61;&#61;&#61;</code> ودالتان:
   <div dir="ltr">

   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```

   </div>

   المسار دالة على شكل <code dir="ltr">def f&#40;session&#44; q&#41;</code>. تعيد قاموسًا، وترفض الطلب باستدعاء <code dir="ltr">pv.fim&#40;&#39;message&#39;&#41;</code>.
2. **في `live_weights_server.py`:** أضف المسارات باستخدام <code dir="ltr">ROTAS.update&#40;tabs.mytab&#95;rotas&#40;&#41;&#41;</code>، واستدعِ <code dir="ltr">tabs.mytab&#95;ligar&#40;...&#41;</code> في نهاية الملف، وقدّم الصفحة في <code dir="ltr">&#95;trata</code>.
3. **في `panel.html`:** قسم الصفحة، ومُدخل واحد في `ABAS`.
4. **في `tests.py`:** مجموعة في `GRUPOS`.

## قواعد الشيفرة التي تكتب في الأوزان

- خذ الحجز باستخدام <code dir="ltr">pv.iniciar&#40;...&#41;</code> حتى لا تلتقي مهمتان أبدًا.
- خذ الملكية باستخدام <code dir="ltr">pv.tomar&#40;session&#44; tab&#44; tensor&#41;</code> قبل الكتابة، وأعدها باستخدام <code dir="ltr">pv.devolver&#40;...&#41;</code>.
- أبقِ القفل `srv.TRAVA` في حوزتك ما دمت تتعامل مع الجلسة.
- أعد الأوزان إلى أصلها داخل `finally`، وتحقق من أن لا شيء يختلف عن الملف.
- قارن كل أثر بضابط عشوائي من الحجم نفسه.

</div>
