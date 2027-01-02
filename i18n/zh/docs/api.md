[English](../../../docs/api.md) · **中文** · [हिन्दी](../../hi/docs/api.md) · [Español](../../es/docs/api.md) · [العربية](../../ar/docs/api.md) · [Hrvatski](../../hr/docs/api.md) · [Български](../../bg/docs/api.md) · [Italiano](../../it/docs/api.md) · [Deutsch](../../de/docs/api.md)

# HTTP API、命令行和 MCP

返回[文档](README.md)。

面板做的一切都通过 `http://127.0.0.1:8198/api/NAME` 进行。参数放在查询字符串或 JSON 正文中，返回的是 JSON。出错时返回 `{"erro": "..."}`，状态码为 400、403 或 500。

名称是葡萄牙语。你需要的名称在下文都有翻译。API 尚未稳定：名称可能会变。

## 谁可以调用什么

| 调用方 | 可以读取和提问 | 可以编辑 |
|---|---|---|
| `PESOS_REDES` 中的另一台电脑 | 可以 | 可以 |
| 同一台机器 | 可以 | 仅在有所有者密钥时 |
| 其他任何人 | 不可以 | 不可以 |

密钥在首次启动时创建。用 `X-Pesos-Dono` 请求头发送：

```sh
KEY=$(sudo cat /etc/pesos-vivo/pesos-dono.chave)
curl -s -H "X-Pesos-Dono: $KEY" -H 'Content-Type: application/json' \
  -d '{"t":"blk.20.ffn_down_shexp.weight","op":"escala","v":0.5,"alcance":"tensor"}' \
  http://127.0.0.1:8198/api/op
```

## 读取

```sh
curl -s http://127.0.0.1:8198/api/estado
curl -s 'http://127.0.0.1:8198/api/ler?t=blk.20.ffn_down_shexp.weight&linha=0&n=3'
```

| 路由 | 参数 | 返回 |
|---|---|---|
| `estado` | | 模型、引擎、找到的张量、已编辑的内容（`editados`）、历史记录 |
| `tensores` | | 所有张量：名称、类型、形状、字节数、地址、能否编辑以及是否已编辑 |
| `ler` | `t` 张量，`linha` 行，`bloco` 块，`col` 起始列，`n` 数量 | 内存中的值（`valores`）和文件中的值（`disco`）、最小值、最大值、均值、范数 |
| `estat` | `t`、`bloco` | 一个块的统计信息 |
| `buscar` | `t`、`cond`、`a`、`b`、`nova` | 搜索。`cond`：`igual` 等于，`maior` 大于，`menor` 小于，`entre` 介于，`abs_maior`，`abs_menor`，`mudou` 已改变，`nao_mudou`。`nova: false` 在上次的命中项中继续筛选 |
| `perguntar` | `texto`、`max_tokens` | 模型的回答（`resposta`）和用到的专家（`ativ`） |
| `diario` | `n` | 日志的最后几行 |
| `edicoes` | | 已保存的编辑 |
| `exportar_estado` | `so_job` | 导出进度（`job`）、已有的副本和可用磁盘空间 |

## 编辑

| 路由 | 参数 | 作用 |
|---|---|---|
| `por` | `t`、`linha`、`coluna`、`bloco`、`valor` | 设置一个值 |
| `op` | `t`、`op`、`v`、`alcance`、`linha`、`bloco` | 修改多个值。`op`：`escala` 乘，`fixar` 设为，`somar` 加，`ruido` 噪声。`alcance`：`linha` 行，`bloco` 块，`tensor`，`achados` 搜索命中项 |
| `linha_vetor` | `t`、`linha`、`vetor`、`modo` | 加上（`somar`）或写入（`fixar`）一整行 |
| `copiar` | `t`、`bloco_o`、`destino`、`bloco_d` | 复制一个块 |
| `desfazer` | | 撤销上一次操作 |
| `restaurar` | `t`，或用 `tudo` 表示全部 | 从文件中把原始内容复制回去 |
| `restauro_referencia` | | 用四个固定问题对原始模型测量两次，并保存为参考 |
| `restauro_verificar` | | 不改动任何权重。返回三个独立结果：`pesos`（权重）、`saida`（模型回答）和 `estado`（面板的已保存状态） |
| `conferir_escrita` | | 把上一次写入在内存中实际改变的内容与所要求的内容进行比较 |
| `direcao_alvos` | `arquivo` | 在应用一个方向文件之前，显示它会写入哪些张量 |
| `salvar`、`carregar`、`apagar_edicao` | `nome` | 保存、加载或删除一个编辑 |
| `exportar` | `modo`、`nome` | 把编辑写入 GGUF。`modo`：`nova` 新建副本，`copia` 更新已导出的副本，`modelo` 当前加载的文件本身。`nome` 是副本的名称 |
| `reserva` | `quem`、`oque`、`pid`、`soltar` | 为需要用多个请求完成编辑的脚本占用权重。如果进程 `pid` 结束，占用会自动释放 |

下面的脚本测量一个编辑，并且总会还原权重：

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

## 各标签页的路由

每个标签页都有自己的路由，以标签页的名称开头。`*_estado` 返回标签页及其任务的状态，可以放心轮询。

| 标签页 | 路由 |
|---|---|
| Targeted answer edit | `answer_edit_estado`、`_criar`、`_ligar`、`_apagar`、`_perguntar`、`_bateria` |
| Steering directions | `steering_estado`、`_criar`、`_ligar`、`_apagar`、`_testar` |
| Pulse | `pulse_estado`、`_mapa`、`_iniciar`、`_parar`、`_abrir`、`_medir`、`_medidas`、`_kl`、`_salvar`、`_canais` |
| Prepare for editing | `preparar_estado`、`_iniciar` |
| Validation | `validation_estado`、`_salvar`、`_julgar`、`_preencher` |
| Edit presets | `presets_estado`、`_ligar`、`_medir` |
| Expert pruning | `expert_pruning_estado`、`_ligar` |
| Persistent edits | `persistent_edits_estado`、`_config`、`_agora` |
| Outlier scan | `outlier_scan_estado`、`_base`、`_varrer`、`_testar`、`_nome` |
| State map | `state_map_estado`、`_medir` |
| Tensor names | `tensor_names_estado`、`_regras`、`_rodar`、`_editar`、`_camadas`、`_partes` |
| Partial load | `partial_load_estado`、`_camadas`、`_medir`、`_gravar`、`_guardar`、`_analisar`、`_criar`、`_puxar`、`_esvaziar` 等 |
| Debugger | `debugger_estado`、`_esperar`、`_rodar`、`_paradas`、`_pausar`、`_comando` |
| Trace 标签页 | `trace_estado`、`_perguntar`、`_parar`、`_modelos`、`_decidir`、`_comparar`、`_breakpoint`、`_nuvem`、`_toque` 等 |
| Agent sandbox | `agent_sandbox_*`、`grader_*`、`conhecer_*`、`caminho_*`、`sandbox_*` |
| 回答视图 | `layer_tracks_estado`、`edit_timeline_estado`、`edit_timeline_trecho`。Answer grid、Expert board 和 Word circuit 使用 Trace 的路由 |
| 捕获引擎 | `attention_heads_estado`、`_ler`、`_escanear`、`_medir`、`_desligar`；`creativity_estado`、`_rodar`、`_parar`；`layer_translator_estado`、`_abrir`、`_ler`、`_coletar`、`_treinar`、`_parar`；`circuit_maker_*` |
| 解读模型 | `model_inspection_*`、`architecture_3d_*`、`finetune_diff_*`、`weight_shapes_*`、`moe_scanner_*`、`tensor_map_*`、`word_set_*`、`coord_tokens_*`、`part_cards_*`、`model_manual_estado`、`retention_map_*`、`layer_twins_*`、`token_experts_*`、`ple_reader_*`、`subject_map_*` |
| 进行编辑 | `fix_answer_estado`、`_iniciar`、`_parar`、`_abrir`；`diff_repair_estado`、`_comparar`、`_procurar`、`_parar`、`_copiar`、`_desfazer`、`_medir`、`_salvar`、`_casos` |
| 测量编辑 | `damage_map_estado`、`_iniciar`、`_parar`、`_bateria`；`effect_test_*`、`edit_dose_*`、`edit_pair_*`、`edit_bisect_*`、`layer_restore_*`、`family_effect_*` |

常用动词：`criar` 创建，`ligar` 打开或关闭，`apagar` 删除，`testar` 测试，`medir` 测量，`iniciar` 开始，`parar` 停止。

## 命令行

不需要面板，在模型所在的机器上以 root 身份运行：

```sh
sudo venv/bin/python live_weights.py mapa ffn_down_shexp                              # list tensors
sudo venv/bin/python live_weights.py ler blk.20.ffn_down_shexp.weight --linha 0       # read
sudo venv/bin/python live_weights.py por TENSOR COLUMN ROW VALUE                      # set one value
sudo venv/bin/python live_weights.py escala blk.20.ffn_down_shexp.weight 0.5          # multiply
sudo venv/bin/python live_weights.py diff                                             # what is edited
sudo venv/bin/python live_weights.py restaurar tudo                                   # restore everything
```

运行着多个模型时，在命令之前加 `--pid N` 来选择进程。

面板运行期间，不要从命令行写入。面板有自己的编辑列表，看不到这一改动，而且命令行不会关闭模型的端口。

## MCP

`mcp_server.py` 是一个基于 stdio 的 MCP 服务器，没有依赖项。在你的智能体中这样注册：

```json
{ "command": "python3", "args": ["/path/to/live-weights/mcp_server.py"] }
```

这样连接的智能体可以读取张量，查看一段文本用到哪些专家，测量模型，以及读取日志。会进行编辑的工具，哪怕只是暂时编辑，在[笼子](internals.md#笼子)之外都会被拒绝。

要连接你正在用的 AI，[weights-mcp](https://github.com/Aero-by-AI/weights-mcp) 更容易安装。它可以读取 GGUF 文件和本面板，开启相应选项后还可以编辑正在运行的模型。它的编辑功能只在模拟面板上测试过。

| 工具 | 用途 |
|---|---|
| `modelo_resumo`、`tensor_ler`、`tensor_estatisticas`、`mapa_de_camadas` | 读取权重 |
| `ativacao`、`atlas_de_roteamento`、`conceitos` | 哪些专家处理什么内容 |
| `perfil_de_capacidade`、`testar_variantes`、`sinal_de_erro` | 测量模型 |
| `diario`、`caderno`、`precedentes`、`placar` | 已经尝试过什么 |
| `desligar_e_ver`、`pular_camada`、`reduzir_posto`、`confirmar_edicao` | 测试一个编辑，仅限在笼子里 |
| `painel`、`nomes` | 读取某个标签页显示的内容，以及按名称查找标签页、张量或路由。仅当该服务器运行在面板所在的机器上时可用 |
