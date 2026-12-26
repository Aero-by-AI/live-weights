[English](../../../docs/development.md) · **中文** · [हिन्दी](../../hi/docs/development.md) · [Español](../../es/docs/development.md) · [العربية](../../ar/docs/development.md) · [Hrvatski](../../hr/docs/development.md) · [Български](../../bg/docs/development.md) · [Italiano](../../it/docs/development.md) · [Deutsch](../../de/docs/development.md)

# 修改代码

返回[文档](README.md)。[每个文件的作用](files.md)列出了所有文件。

没有构建步骤，也没有框架：只有使用 `numpy` 和 `gguf` 的 Python，以及一个 HTML 文件。界面和消息是英语，代码中的名称是葡萄牙语。

## 运行测试

```sh
venv/bin/python tests.py              # everything
venv/bin/python tests.py pulse        # one group: regras, unificacao, partial_load, debugger, trace, pulse
venv/bin/python tests.py pulse PulseCase.test_refuses_what_is_missing    # one test
```

测试需要 Linux，但不需要模型、GPU 或 root。它们在虚构的模型和模拟的内存上运行。

想在没有 GPU 的情况下试用 Debugger，请使用 [`engine/gufo-debugger/fake_engine.py`](../../../engine/gufo-debugger/fake_engine.py)。

## 编辑页面

每个页面都是 `panel.html` 中的一节，位于 `<!-- ===== TAB name (was name.html) ===== -->` 之下。文件改动后服务器会重新读取，所以刷新页面就够了。修改 Python 文件则需要重启服务器；模型会保留已有的编辑，但 **Undo** 会丢失历史记录。

## 添加标签页

1. **`tabs.py`：** 一节代码，以 `# ===== mytab (was mytab.py) =====` 开头，包含两个函数：
   ```python
   def mytab_ligar(srv):                      # called once, at start
       global mytab_SRV
       mytab_SRV = srv
       srv.SEM_TRAVA.update(mytab_rotas())    # these routes take the lock themselves
       srv.SO_DONO.update({'mytab_run'})      # every route that can leave an edit on

   def mytab_rotas():
       return {'mytab_state': mytab_r_state, 'mytab_run': mytab_r_run}
   ```
   路由的形式是 `def f(session, q)`。它返回一个字典，拒绝时用 `pv.fim('message')`。
2. **`live_weights_server.py`：** 用 `ROTAS.update(tabs.mytab_rotas())` 添加路由，在文件末尾调用 `tabs.mytab_ligar(...)`，并在 `_trata` 中提供页面。
3. **`panel.html`：** 页面那一节，以及 `ABAS` 中的一个条目。
4. **`tests.py`：** `GRUPOS` 中的一个组。

## 写入权重的代码须遵守的规则

- 用 `pv.iniciar(...)` 取得占用权，这样两个任务永远不会撞在一起。
- 写入前用 `pv.tomar(session, tab, tensor)` 取得所有权，之后用 `pv.devolver(...)` 归还。
- 操作会话期间持有 `srv.TRAVA`。
- 在 `finally` 中还原权重，并检查与文件没有任何差异。
- 每个效果都要与同样大小的随机对照比较。
