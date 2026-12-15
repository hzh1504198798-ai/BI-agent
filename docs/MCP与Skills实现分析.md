# MCP与Skills实现分析

> **重构更新**　网页和命令行已统一到工作区，电商能力改为领域技能。以下阶段记录保留当时的文件编号、行号和实验数据。当前操作与路径请看[统一工作台与电商技能](统一工作台与电商技能.md)和[两分钟演示](demo.md)。

[总规划](项目全面解析与答辩准备规划.md)　·　第 6 阶段　·　2026-12-14　·　`4c9575b`

[智能体功能与架构说明](智能体功能与架构说明.md)　·　[Agent Loop实现与循环机制分析](Agent%20Loop实现与循环机制分析.md)　·　[Tool Use工具调用机制分析](Tool%20Use工具调用机制分析.md)　·　[多智能体架构分析](多智能体架构分析.md)

## 一、先用两道题分清概念

| 用户的问题 | 主管选择 | 程序实际做什么 | 证据 |
|---|---|---|---|
| 把 10 美元折算成人民币 | mcp | 客户端与本地进程通信，按名称调用 fx_rate | [`test_s08_mcp.py · test_the_supervisor_routes_a_question_to_an_external_tool`](../tests/test_s08_mcp.py#L64) |
| 当前工作区有哪些指标口径 | metrics | 在当前进程调用 run_metric_skill 读取口径 | [`test_s07_health.py · test_metric_skill_lists_what_was_remembered`](../tests/test_s07_health.py#L106) |

MCP 是模型上下文协议。在这个项目中，它约定应用怎样发现另一个进程提供的工具、怎样带参数请求执行并取回结果。Skill 在这里指封装好业务目的、输入和输出的一项内置能力。两者可以服务同一主管，但执行边界不同。普通 Python 函数、JSON 资源和图节点本身不能证明发生了协议通信。

## 二、MCP 客户端和服务端如何连接

1. **配置**　[.mcp.json](../.mcp.json) 声明 datasource。[`mcp_client.py · load_config`](../src/bi_agent/tools/mcp_client.py#L55) 把解释器占位符展开为当前 Python，把根目录占位符展开为项目路径，组装 command、args、env 和 read_only。未写 read_only 时当前实现默认取真。文件缺失或 JSON 读取失败通常返回空列表。
2. **启动与注册**　[`mcp_datasource.py L16`](../scripts/mcp_datasource.py#L16) 导入 Python MCP SDK 的 MCPServer，三个 `@server.tool` 负责注册。直接运行脚本时调用 server.run()。客户端使用 StdioServerParameters 和 stdio_client，靠子进程的标准输入输出交换消息。无需单独配置 HTTP 地址。
3. **发现**　[`universal_ui.py · _render_mcp_tools`](../src/bi_agent/universal_ui.py#L257) 和 [`supervisor.py · classify_node`](../src/bi_agent/agents/supervisor.py#L502) 都会请求工具列表。[`mcp_client.py · available_tools`](../src/bi_agent/tools/mcp_client.py#L224) 先查配置，再查进程内缓存，默认 300 秒。[`mcp_client.py · discover`](../src/bi_agent/tools/mcp_client.py#L150) 逐个服务调用 [`mcp_client.py · _list_tools`](../src/bi_agent/tools/mcp_client.py#L107)，初始化 ClientSession 后 list_tools()，保留名称、说明、服务名、只读标记和输入结构。
4. **交给模型**　[`supervisor.py · build_classify_prompt`](../src/bi_agent/agents/supervisor.py#L137) 仅拼接前六个工具的名称和说明。要求返回 JSON 的 tool 和 arguments。客户端保留的完整 inputSchema 没有自动拼进该提示。页面列出的数量也可能多于进入提示的数量。
5. **选择与解析**　[`supervisor.py · SupervisorPlan`](../src/bi_agent/agents/supervisor.py#L73) 校验意图、工具名和参数字典。[`supervisor.py · mcp_node`](../src/bi_agent/agents/supervisor.py#L570) 用工具名查表。若已选 mcp 却没给名字，[`mcp_client.py · guess_tool`](../src/bi_agent/tools/mcp_client.py#L204) 尝试用关键词猜名称，无法补足金额或文件路径。[`supervisor.py · heuristic_plan`](../src/bi_agent/agents/supervisor.py#L186) 没有独立的 mcp 分支。缺少聊天模型时，页面即使能列出工具，也不能保证自然语言会触发调用。
6. **执行**　[`mcp_client.py · call_tool`](../src/bi_agent/tools/mcp_client.py#L167) 先检查允许条件，重新读取配置并查服务器，然后在默认 20 秒的等待限制内运行 [`mcp_client.py · _call_tool`](../src/bi_agent/tools/mcp_client.py#L134)。这里新建会话、初始化并调用 session.call_tool。发现时的会话已经关闭，缓存只保存工具描述。
7. **返回**　[`mcp_client.py · _text_of`](../src/bi_agent/tools/mcp_client.py#L89) 先拼接 content 中的文本，没有文本时尝试序列化 structuredContent。主管把字符串放入 doc_answer，记录 skill_mcp，再由 synthesize_node 组合答案。此分支没有将结果再次交给聊天模型自行决定下一步。

```mermaid
sequenceDiagram
    participant S as 主管或页面
    participant C as MCP客户端
    participant D as 本地数据服务
    participant M as 分类模型
    S->>C: available_tools
    opt 缓存未命中
        C->>D: 启动并初始化发现会话
        C->>D: list_tools
        D-->>C: 名称、说明和参数结构
    end
    C-->>S: 工具描述列表
    S->>M: 问题和至多六个工具的名称与说明
    M-->>S: 意图、工具名、参数字典
    S->>C: call_tool
    C->>C: 检查允许条件和配置
    C->>D: 新建会话并调用指定工具
    D-->>C: 工具结果
    C-->>S: 文本
    S->>S: 记录事件并汇总
```

### 服务器究竟提供了什么

| 工具与代码 | 参数与处理 | 返回与边界 |
|---|---|---|
| [`mcp_datasource.py · list_data_files`](../scripts/mcp_datasource.py#L61) | directory 默认 data/samples，检查路径后递归枚举 | 最多 50 项，列出 CSV、TSV、MD、TXT，不含 Excel。目录错误返回说明 |
| [`mcp_datasource.py · read_csv_head`](../scripts/mcp_datasource.py#L79) | path 必填，rows 默认 5，限制至 1–20。先定位文件，再按 utf-8-sig 和 CSV 读取 | 每行前 8 列，通常为表头加指定数据行。读取路径和工作区表名是两回事。该函数未单独严格校验扩展名，不能承诺只读上传的 CSV |
| [`mcp_datasource.py · fx_rate`](../scripts/mcp_datasource.py#L95) | currency 默认 USD，amount 默认 1。代码内 USD 7.10、EUR 7.75、BRL 1.32、CNY 1.0 | 按固定系数乘以金额并显示两位小数。未知币种返回提示。仅供离线演示 |

### 三个容易误判的证据

- 工具列表可见，只证明发现结果可用。[`supervisor.py L162`](../src/bi_agent/agents/supervisor.py#L162) 的固定意图列表漏写 mcp，而 L146–148 又要求使用它。即使本地协议测试成功，也无法推出真实分类模型稳定选中这个工具。
- [`mcp_client.py · allowed`](../src/bi_agent/tools/mcp_client.py#L40) 对 read_only 为真的服务直接允许，其他情况再查名称。这个标记体现了对配置的信任。当前三个工具的实际范围要逐一读服务实现，SQL 只读校验并不覆盖 MCP。演示仅使用公开样例目录。
- 发现失败可能被跳过，空列表也可能被缓存。发现阶段没有复用调用阶段的 20 秒外层限制。发生异常可核对配置、解释器和服务是否可启动。未知工具、外币不支持或 SDK 错误文本与有效结果都可能是非空字符串，需检查正文及事件。

## 三、Skills 的真实组织方式

[`skills/__init__.py · Skill`](../src/bi_agent/skills/__init__.py#L15) 定义冻结的数据类，保存 name 和 description，describe 生成可读说明。HEALTH_SKILL、METRIC_SKILL 和 ECOMMERCE_SKILL 放入 SKILLS 元组。**实际执行路径由主管的意图判断和图节点直接连接。** 目前没有看到运行时遍历该元组自动注册、按目录加载技能包、按技能描述动态规划或任意组合技能的调用链。

| 业务技能 | 选择方式 | 输入、执行与返回 | 边界 |
|---|---|---|---|
| 电商分析 | 订单来源、问句、指标记忆兼容 | [plan_ecommerce](../src/bi_agent/skills/ecommerce.py) 生成带参数的查询，沿用取数及分析子图 | 不支持的筛选走通用流程，固定查询失败不让模型改写 |
| 数据体检 | health 意图，或页面体检区域 | [`supervisor.py · health_node`](../src/bi_agent/agents/supervisor.py#L886) → [`skills/__init__.py · run_health_skill`](../src/bi_agent/skills/__init__.py#L34) → audit_workspace → read_profiles → [`health.py · audit`](../src/bi_agent/ingestion/health.py#L113) → format_report。读工作区数据库路径，返回空值、类型、时段、可能的关联和指标建议 | 依据已有画像。候选关联要核对，中文订单号的表达式建议可能写成 order_id |
| 口径核对 | metrics 意图 | [`supervisor.py · metric_node`](../src/bi_agent/agents/supervisor.py#L881) → [`skills/__init__.py · run_metric_skill`](../src/bi_agent/skills/__init__.py#L38) → [`memory.py · load`](../src/bi_agent/memory.py#L55)。按工作区列出表达式、来源和版本，空记录给说明 | 当前同时展示来源和过滤条件，仍需核对实际 SQL。该技能负责读，编辑在 [`universal_ui.py · _render_memory_panel`](../src/bi_agent/universal_ui.py#L598) |

```mermaid
flowchart LR
    A["主管分类"] --> B{"意图"}
    A -->|命中电商口径| H["参数化 SQL → 校验执行 → 分析绘图"] --> G
    B -->|health| C["health_node"]
    B -->|metrics| D["metric_node"]
    C --> E["读取画像、审计、格式化"]
    D --> F["读取工作区指标记忆"]
    E --> G["synthesize_node"]
    F --> G
```

- **发现与执行**　模型提示和离线关键词描述了固定意图。主管把 health 和 metrics 各自连到固定函数，主图中两条边分别走向汇总，没有先自动体检再自动修改口径的组合流程。
- **与工具的关系**　技能可以组织若干底层动作，例如“体检”内部包含读画像、审计和报告。MCP 的单次换算解决一个外部计算请求。追踪名 skill_mcp 也不会把 MCP 服务自动变为 SKILLS 中的内置业务技能。
- **与运营卡片的关系**　[销售运营手册](../src/bi_agent/knowledge/sales_playbook.json) 是内容资源。[`advice.py · retrieve_sales_advice`](../src/bi_agent/advice.py#L14) 按关键词选择，主管组合文字。卡片里的补货、发券、回访都是供人试验的建议，应用不会替用户执行这些业务操作。

## 四、可复核的演示证据

2026-12-14 在当前提交的临时副本上运行离线全套测试，200 项通过，耗时 64.31 秒。包含 [MCP 测试文件](../tests/test_s08_mcp.py) 的八个测试函数。下表按证明力度区分。

| 检查 | 实际覆盖 | 不能据此宣称 |
|---|---|---|
| 加载配置、发现、缓存 | 发现三个有名工具，连续读取缓存返回同一列表 | 每次都启动新进程发现，或缓存实时反映配置变更 |
| [`test_s08_mcp.py · test_a_read_only_tool_can_be_called`](../tests/test_s08_mcp.py#L31) | 通过本地 MCP 调用 100 美元换算，断言结果含 710.00 CNY，并实际列出商店样例目录 | 连接实时外汇平台 |
| [`test_s08_mcp.py · test_the_supervisor_routes_a_question_to_an_external_tool`](../tests/test_s08_mcp.py#L64) | 预设意图 mcp、工具 fx_rate、参数 USD 和 10，走真实主管和本地服务，断言意图、成功状态及 CNY 文本 | 真实在线模型每次都能选对工具或金额。该用例没有精确断言 71.00 |
| 名称和路径检查 | 拒绝指定的不允许操作，验证示例服务的越界路径提示 | 所有接入的第三方服务都只有只读权限 |
| [`test_s08_mcp.py · test_the_supervisor_reports_an_unknown_tool`](../tests/test_s08_mcp.py#L92) | 能提示找不到工具。测试仅查文本 | 状态字段必然为 clarify。[`supervisor.py · mcp_node`](../src/bi_agent/agents/supervisor.py#L570) 返回 clarify，但 [`supervisor.py · synthesize_node`](../src/bi_agent/agents/supervisor.py#L767) 在 doc_answer 非空时会重算为 ok |
| [`test_s07_health.py · test_health_skill_answers_from_the_profile`](../tests/test_s07_health.py#L96) 和口径测试 | 核对画像生成的体检结果和已有口径。独立订单回放还得到 skill_metrics ok，读出销售额 = SUM(amount)，自动 v1 | 支持动态安装任意外部 Skill |

**现场排查顺序**　先看页面有无“外部工具（MCP）”，再查 supervisor_classify 是否选 mcp，最后看 skill_mcp 和正文。若列表都没有，先核对解释器和子进程环境。此次最初受限环境卡在 Windows 的 asyncio 事件循环创建，本地通信建立前已停顿。换到能建立本机通信的环境后，未改项目源码即通过整套测试。因此本次停顿不能归因于工具业务函数。

**答辩表达**

> 我用 MCP SDK 接入了一个独立的本地数据服务。程序先发现工具，再让主管按名称和参数发起调用。我能用固定汇率验证通信。数据体检和口径核对是另外两项代码定义的内置技能，当前由固定意图触发。动态技能市场、任意技能组合和实时行情都超出了当前实现。
