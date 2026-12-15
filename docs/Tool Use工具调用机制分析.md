# Tool Use工具调用机制分析

> **重构更新**　网页和命令行已统一到工作区，电商能力改为领域技能。以下阶段记录保留当时的文件编号、行号和实验数据。当前操作与路径请看[统一工作台与电商技能](统一工作台与电商技能.md)和[两分钟演示](demo.md)。

[总规划](项目全面解析与答辩准备规划.md)　·　第 5 阶段　·　2026-12-14　·　`4c9575b`

[智能体功能与架构说明](智能体功能与架构说明.md)　·　[Agent Loop实现与循环机制分析](Agent%20Loop实现与循环机制分析.md)　·　[MCP与Skills实现分析](MCP与Skills实现分析.md)　·　[多智能体架构分析](多智能体架构分析.md)

## 一、老师问“你这里的工具是谁选的”

当前系统有三种不同的调用方式。最直接的模型选工具案例是外部 MCP。SQL 和分析代码则是程序先选定执行器，模型提交待执行内容。检索、常规统计和绘图等步骤主要由程序调用。

[`models.py · DeepSeekModel`](../src/bi_agent/models.py#L32) 用聊天接口传入一条包含提示的用户消息，要求 JSON 对象。项目自行编写各任务的输出约定和解析逻辑。该调用处没有向 SDK 传原生 tools 列表或消费 tool_calls 消息。因而应展示**自定义结构化请求和程序调度**，不要把所有 Python 函数统称为模型调用的工具。

```mermaid
flowchart TD
    A["主管收集工作区摘要、历史和工具说明"] --> B{"解析模型计划或规则回退"}
    B -->|mcp| C["解析 tool 与 arguments"]
    C --> D{"工具存在，策略允许"}
    D -->|是| E["MCP 客户端调用服务"]
    D -->|否| F["给出提示或拒绝"]
    B -->|需要数据| G["检索表结构，构造 SQL 提示"]
    G --> H["模型返回 sql 与 params"]
    H --> I{"语句及字段校验"}
    I -->|通过| J["SQLite 只读执行"]
    I -->|可修复且未超限| H
    I -->|拒绝或达到上限| F
    J -->|可修复且未超限| H
    J -->|成功| K{"分析路由"}
    J -->|不可恢复| F
    K -->|普通统计| L["Pandas 和确定性算法"]
    K -->|开放统计| M["模型给出代码，检查后交给子进程"]
    M -->|可恢复且还有机会| M
    M -->|回退| L
    L --> N["生成可选图表，核对数字"]
    M -->|成功| N
    B -->|资料、技能、纯建议| O["检索资料或调用内置业务函数"]
    E --> P["汇总回答及证据"]
    F --> P
    N --> P
    O --> P
```

图中 SQL 重试和分析重试均受各自上限控制。为便于读图，省略可选的第二次归因查询以及分类时的直接澄清和拒绝。

## 二、逐项核对选择、参数、执行与反馈

### 1. 按名称请求的外部工具

共同入口为 [服务配置](../.mcp.json) → [`mcp_client.py · discover`](../src/bi_agent/tools/mcp_client.py#L150) → [`supervisor.py · build_classify_prompt`](../src/bi_agent/agents/supervisor.py#L137) → [`supervisor.py · parse_plan`](../src/bi_agent/agents/supervisor.py#L252) → [`supervisor.py · mcp_node`](../src/bi_agent/agents/supervisor.py#L570) → [`mcp_client.py · call_tool`](../src/bi_agent/tools/mcp_client.py#L167)。服务端通过 @server.tool 注册。客户端从服务发现而来，模型能看到名称与描述，返回一个工具名和一个参数字典。

| 目的与执行点 | 参数由谁生成、如何检查 | 真实返回、异常与反馈 |
|---|---|---|
| 目录枚举 [`mcp_datasource.py · list_data_files`](../scripts/mcp_datasource.py#L61) | 模型给 directory 或服务用默认目录。服务解析路径并检查目录 | 返回最多 50 个相对路径，错误时返回文字。不会自动依次打开这些文件 |
| 预览文件 [`mcp_datasource.py · read_csv_head`](../scripts/mcp_datasource.py#L79) | 模型给 path 和可选 rows。服务定位文件，把行数限制在 1–20 | 读取表头和样例行，最多展示 8 列。找不到文件会给下一步提示，程序没有据此自动再调目录工具 |
| 静态换算 [`mcp_datasource.py · fx_rate`](../scripts/mcp_datasource.py#L95) | 模型可给 currency 和 amount。服务将币种转为大写，按字典匹配 | 返回换算文字或不支持币种的说明，直接进入汇总。没有在线行情请求 |

参数检查分三层。主管约束 tool 为字符串、arguments 为字典。客户端查名称和允许条件。具体参数的类型、默认值与业务范围由服务接口及函数承担。不能宣称客户端已按完整 inputSchema 做逐字段预校验。

### 2. 模型生成内容，由指定执行器处理

| 能力与入口 | 暴露给模型的信息和请求格式 | 解析、执行、失败及反馈 |
|---|---|---|
| 取数 [`sql_agent.py · generate_node`](../src/bi_agent/agents/sql_agent.py#L236) | 问题、允许表、召回画像、口径、明细或归因形状、可选修正信息。要求 sql、params、rationale | [`sql_agent.py · _parse_sql`](../src/bi_agent/agents/sql_agent.py#L161) 兼容 sql/query/statement，只将列表参数转成元组。[`sql_guard.py · validate_sql`](../src/bi_agent/tools/sql_guard.py#L120) 检查语句，[`sql_guard.py · execute_readonly_sql`](../src/bi_agent/tools/sql_guard.py#L216) 执行。能修复时回送错误，成功返回 QueryResult |
| 开放统计 [`analyst_agent.py · sandbox_node`](../src/bi_agent/agents/analyst_agent.py#L99) | 按 OPEN_HINTS 和模型是否可用进入。[`sandbox.py · prompt_for_code`](../src/bi_agent/tools/sandbox.py#L221) 给列与前五行样本，要求 code、rationale 和 result 变量 | 取 code 或 python，[`sandbox.py · check_code`](../src/bi_agent/tools/sandbox.py#L108) 检查语法树，[`sandbox.py · run_restricted_pandas`](../src/bi_agent/tools/sandbox.py#L161) 用临时目录和子进程处理已返回的行。失败可带错误重试，最终可回退。成功由 result_to_rows 统一输出 |
| 电商技能 [plan_ecommerce](../src/bi_agent/skills/ecommerce.py) | 按工作区表结构、口径和问句匹配 | 参数化查询交给 [SQL 专员](../src/bi_agent/agents/sql_agent.py) 校验执行。未匹配时可进入通用规划，已命中的固定查询失败时不会交给模型改写 |

执行器通过图节点、函数引用和明确的条件边接入。这里没有让模型从全部 Python 函数中自行挑选入口。受限计算只拿到取数结果，若原始明细超过返回上限，基于截断数据算分位数或相关性可能偏离全体数据。

### 3. 由程序调度的内部能力

| 用途与调用链 | 选择依据、输入和输出 | 异常或限制 |
|---|---|---|
| 查表结构 [`sql_agent.py · retrieve_node`](../src/bi_agent/agents/sql_agent.py#L192) → [`retriever.py · retrieve_rag_context`](../src/bi_agent/rag/retriever.py#L98) | 取数固定前置步骤，按问题和工作区召回表画像，给写 SQL 的模型 | 没命中最多补八张表，不能保证覆盖更大的工作区 |
| 查制度 [`supervisor.py · documents_node`](../src/bi_agent/agents/supervisor.py#L598) → [`supervisor.py · answer_from_documents`](../src/bi_agent/agents/supervisor.py#L268) | documents 分支最多请求 4 段资料、2 项结构。将资料正文和编号交给模型归纳 | 只保留已召回编号。无可用回答或无有效引用时改用片段；仍不能自动证明每句话都被引用支持 |
| 数据体检 [`skills/__init__.py · run_health_skill`](../src/bi_agent/skills/__init__.py#L34) | health 分支读取画像，计算质量提示、指标建议与关联候选 | 不发任意业务 SQL，读取元数据仍属于访问数据库 |
| 口径查询 [`skills/__init__.py · run_metric_skill`](../src/bi_agent/skills/__init__.py#L38) | metrics 分支读取表达式、来源和版本 | 没有记录时给说明。不会凭问题自动确认业务定义 |
| 口径学习 [`supervisor.py · sql_node`](../src/bi_agent/agents/supervisor.py#L617) → [`memory.py · extract_measure`](../src/bi_agent/memory.py#L135) | 读已有提示，成功后提取可识别聚合，写入工作区记忆 | 跳过手工定义。保存业务元数据与用户只读查数是不同权限边界 |
| 运营卡片 [`advice.py · retrieve_sales_advice`](../src/bi_agent/advice.py#L14) | 纯建议可直接匹配，涉及日期或趋势可先算数据。通用台按关键词选最多三张 | 卡片以外可能返回无匹配，当前按手册关键词匹配顺序展示 |
| 趋势、分组、贡献 [`analytics.py · analyse`](../src/bi_agent/tools/analytics.py#L381) | 按时间、数值和维度列识别结果形状，返回 AnalysisBundle | 形状不合适时显示表格。只看统计形状无法校验业务语义 |
| 二次归因 [`supervisor.py · attribute_node`](../src/bi_agent/agents/supervisor.py#L709) | 趋势条件满足时主管构造子问题，再调取数和分析 | 无维度时保留已有结果。程序控制最多追加一次 |
| 数字与图形 [`analyst_agent.py · chart_node`](../src/bi_agent/agents/analyst_agent.py#L166) → [`analytics.py · generate_plotly_chart`](../src/bi_agent/tools/analytics.py#L713)，[`analyst_agent.py · verify_node`](../src/bi_agent/agents/analyst_agent.py#L175) | 依据 bundle 的类型、标签和值画图，并检查数值对应 | 无图形类型时可以返回空图。校验提醒不会强制重跑查询 |
| 追踪 [`telemetry.py · record_event`](../src/bi_agent/telemetry.py#L35) → [`telemetry.py · export_trace_summary`](../src/bi_agent/telemetry.py#L76) | 各节点主动写入同一 trace_id 的事件，页面读取摘要 | 写入失败可记警告，用量字段可能缺失。没有证据时不补造数字 |

建库、删除或重命名工作区、导入自有订单、导出 CSV、按按钮编辑口径属于页面操作，未作为上述模型可选工具公开。评测脚本和 CLI 同样是独立入口。

## 三、一次真实的本地服务调用

案例来自 [`test_s08_mcp.py · test_the_supervisor_routes_a_question_to_an_external_tool`](../tests/test_s08_mcp.py#L64)，本轮完整离线测试已运行。测试先有一个 HR 工作区，用户问“把 10 美元折算成人民币”。这说明请求可以脱离人事表的统计内容，借助外部工具解决。

1. **提出请求**　测试用 MCPModel 代替在线模型，收到主管提示后返回下面的对象。这一步控制了模型决策，方便单独检查后续执行。

```json
{"intent":"mcp","tool":"fx_rate","arguments":{"currency":"USD","amount":10}}
```

2. **解析**　SupervisorPlan.model_validate 处理 JSON 字典，主管把名称与参数放入状态。mcp_node 查发现列表，不接受未知的工具名直接运行。
3. **执行**　call_tool 查配置和策略，_call_tool 通过 ClientSession 把 fx_rate 和参数送给实际服务。服务用 10 × 7.10 算出 71.00 CNY。该数字是按代码复算，主管测试断言包含 CNY。独立的 100 美元调用用例精确核对 710.00 CNY。
4. **反馈**　服务结果被压为文本，记录 skill_mcp，再进入主管汇总。没有 SQL，也没有自动发起第二次工具选择。若模型只返回 mcp 而没给参数，即使猜对了 fx_rate，也可能使用服务默认的 1 美元，必须核对返回金额。

[`supervisor.py L580`](../src/bi_agent/agents/supervisor.py#L580)–596

```python
        if not name:
            name = guess_tool(state.get("question", ""), list(tools.values()))
        tool = tools.get(name)
        if tool is None:
            available = "、".join(tools) or "（没有已配置的外部工具）"
            return {
                "status": "clarify",
                "doc_answer": f"没有找到外部工具「{name}」。当前可用：{available}。",
            }
        started = time.monotonic()
        output = call_tool(tool, dict(state.get("mcp_arguments") or {}))
        record_event(
            trace_path, state.get("trace_id", ""), "skill_mcp",
            tool=tool.name, server=tool.server,
            elapsed_ms=round((time.monotonic() - started) * 1000),
        )
        return {"status": "ok", "doc_answer": output}
```

## 四、如何证明工具执行正确

- 看到提示里的工具名称，只能证明它被展示给模型。看到 JSON 可以确认计划内容；继续看调用处、返回值以及断言才可证明执行。
- SQL 的追踪里，sql_generate、sql_check 和 sql_execute 含义不同。检查失败时完全可以有 SQL 文本却没有执行事件。[`universal_ui.py · _render_evidence`](../src/bi_agent/universal_ui.py#L348) 仅根据是否有 response.sql 显示通过文案，演示时必须同时核对状态与原始追踪。
- 工具调用成功也可能给出不合业务预期的结果。例如整单金额再乘件数仍是合法 SQL。应独立复算小样本，确认业务口径。
- 本轮 [SQL 回放](Agent%20Loop实现与循环机制分析.md) 演示了数据如何进入下一次提示。MCP 的正常结果直接汇总，资料检索的片段用于模型归纳。三种反馈去向要分开回答。

> 我会先说明模型决定了什么，再指出哪段代码真正执行。外部工具由主管返回名称和参数，SQL 由取数模型生成后交给只读执行器，图表则由程序根据结果形状决定。每条路径都有自己的证据和失败处理。
