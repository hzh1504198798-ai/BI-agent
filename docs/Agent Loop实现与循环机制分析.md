# Agent Loop实现与循环机制分析

> **重构更新**　网页和命令行已统一到工作区，电商能力改为领域技能。以下阶段记录保留当时的文件编号、行号和实验数据。当前操作与路径请看[统一工作台与电商技能](统一工作台与电商技能.md)和[两分钟演示](demo.md)。

[总规划](项目全面解析与答辩准备规划.md)　·　第 4 阶段　·　2026-12-14　·　`4c9575b`

[智能体功能与架构说明](智能体功能与架构说明.md)　·　[Tool Use工具调用机制分析](Tool%20Use工具调用机制分析.md)　·　[MCP与Skills实现分析](MCP与Skills实现分析.md)　·　[多智能体架构分析](多智能体架构分析.md)

## 1　最有说服力的循环在哪里

Agent Loop 指系统执行一步动作、观察结果，再据此决定继续、修正或结束的过程。这里最清楚的实例是**通用取数专员收到列名错误后重新请求模型生成 SQL**。本项目中，程序规定了可以走的路径，模型负责在路径内提出候选动作。主图的每个请求都从分类走向汇总，普通成功查询只需生成一次。

| 层级 | 控制者 | 上一步怎样影响下一步 | 结束条件 |
|---|---|---|---|
| 页面多轮 | [`universal_ui.py · _ask`](../src/bi_agent/universal_ui.py#L448) | 最近问答保存在会话，等用户发出下一问 | 当前请求返回后等待用户 |
| 主管主图 | [`supervisor.py · build_supervisor_graph`](../src/bi_agent/agents/supervisor.py#L476) | 意图、是否缺字段、取数是否成功、是否需要归因决定下一节点 | synthesize → END。MAX_STEPS=8 作为图递归限制，独立于 SQL 次数 |
| SQL 子图 | [`sql_agent.py · build_sql_subgraph`](../src/bi_agent/agents/sql_agent.py#L169) | 校验或执行反馈可返回 generate，错误和前次 SQL 进入新提示 | 成功、拒绝、澄清、不可恢复错误，或默认三次生成耗尽 |
| 开放统计 | [`analyst_agent.py · sandbox_node`](../src/bi_agent/agents/analyst_agent.py#L99) | SandboxError 的信息带入下一次代码生成 | 最多两次尝试。一般异常提前跳出，失败可回退到普通统计 |
| 电商固定指标 | [plan_ecommerce](../src/bi_agent/skills/ecommerce.py) → [run_sql_agent](../src/bi_agent/agents/sql_agent.py) | 参数化 SQL 通过相同的只读检查，失败时返回提示 | 固定口径只执行一次，禁止让模型重写 |
| MCP | [`supervisor.py · mcp_node`](../src/bi_agent/agents/supervisor.py#L570) | 解析工具名和参数，调用一次，文本交给汇总 | 没有通用“工具结果再交回模型选下一工具”的返回边 |

## 2　从请求到停止

```mermaid
flowchart TD
    A["页面提交 → run_assistant"] --> B["classify_node 分类与检查"]
    B --> C{"route_classify"}
    C -->|资料、技能或 MCP| D["各自执行一次"]
    C -->|缺证据、澄清、拒绝或纯建议| S["synthesize_node"]
    D --> S
    C -->|需要数据| R["sql_node → retrieve"]
    R --> G["generate 构造提示并请求模型"]
    G --> K{"check 校验候选"}
    K -->|有效| E{"execute 只读查询"}
    K -->|可修复| T{"生成次数还有余额"}
    E -->|可修复| T
    T -->|是，附反馈| G
    T -->|否| F["子图结束并返回状态"]
    K -->|澄清、拒绝或不可恢复| F
    E -->|超时或不可恢复| F
    E -->|成功| P["analyst_node 统计、制图、核验"]
    P --> U{"需要追加归因且趋势可用"}
    U -->|是| V["attribute_node 至多追加一轮取数和分析"]
    U -->|否| S
    V --> S
    F --> S
    S --> Z["END 返回页面"]
```

图中合并了空操作节点。缺少表时 retrieve 写入 clarify，图依旧经过 generate 和 check 的短路判断，不会因此请求写 SQL。取数失败和分析未完成时还需检查主管的最终状态。下面是三个关键控制点。

### A　谁决定做什么

[`supervisor.py · run_assistant`](../src/bi_agent/agents/supervisor.py#L927) 读取工作区画像和文档来源，组装问题、历史、编号与路径。[`supervisor.py · classify_node`](../src/bi_agent/agents/supervisor.py#L502) 把问题、最多三轮历史、数据集摘要及可发现的外部工具写入分类提示。模型返回 JSON，parse_plan 校验字段。分类不可用时走关键词规则。[`supervisor.py · route_classify`](../src/bi_agent/agents/supervisor.py#L863) 根据意图走分支，模型没有直接调用数据库的接口。

### B　什么信息回到模型

[`sql_agent.py · retrieve_node`](../src/bi_agent/agents/sql_agent.py#L192) 获取相关表结构，未命中时按上限补候选表。[`sql_agent.py · build_prompt`](../src/bi_agent/agents/sql_agent.py#L97) 提供允许表、结构、预期形状、口径与问题。[`sql_agent.py · _parse_sql`](../src/bi_agent/agents/sql_agent.py#L161) 解析 SQL 和绑定参数。遇到可修复错误，检查或执行节点把 previous_sql 和 error_message 放进状态。下一轮提示中的实际代码如下。

[`sql_agent.py L117`](../src/bi_agent/agents/sql_agent.py#L117)–123

```python
    if previous_sql:
        repair = (
            "\nThe previous attempt failed. Rewrite it.\n"
            f"Previous SQL: {json.dumps(previous_sql, ensure_ascii=False)}\n"
            f"Failure: {json.dumps(error, ensure_ascii=False)}\n"
            "Keep the original intent and return a corrected single SELECT.\n"
        )
```

这个判断有一个边界。若第一次回复完全没有 SQL，仍可能再生成，但 previous_sql 为空时，上面整段错误提示不会拼接。成功结果则以 QueryResult 传给分析专员。常规统计、绘图和汇总直接由代码完成。只有触发开放统计时，分析端才会把列和样本行另交给模型写计算代码。

### C　哪条边能回去

[`sql_agent.py L363`](../src/bi_agent/agents/sql_agent.py#L363)–372

```python
    def route_check(state: SqlAgentState) -> str:
        status = state.get("status") or ""
        if status == RETRYABLE:
            return "generate"
        if status:
            return END
        return "execute"

    def route_execute(state: SqlAgentState) -> str:
        return "generate" if state.get("status") == RETRYABLE else END
```

[`sql_agent.py L379`](../src/bi_agent/agents/sql_agent.py#L379)–383

```python
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "check")
    graph.add_conditional_edges("check", route_check, [END, "generate", "execute"])
    graph.add_conditional_edges("execute", route_execute, [END, "generate"])
```

[`sql_agent.py · check_node`](../src/bi_agent/agents/sql_agent.py#L280) 和 [`sql_agent.py · execute_node`](../src/bi_agent/agents/sql_agent.py#L309) 在决定返回状态前检查次数。generate 每发起一次请求就消耗一次机会。默认 3 是包含首次生成在内的总次数。回边直接到 generate，沿用先前召回结果，不会每次重建索引。

| 观察到的事件 | 后续行为 | 关键位置 |
|---|---|---|
| 未知列、语法错误 | 可重试，保留错误及已有语句 | [`sql_guard.py · classify`](../src/bi_agent/tools/sql_guard.py#L280) |
| 模型返回空语句 | 在 check 中检查剩余次数 | [`sql_agent.py L270`](../src/bi_agent/agents/sql_agent.py#L270) |
| 触及查询策略限制 | 子图 rejected，终止修正。主管最终状态另经汇总转换 | [`sql_guard.py L288`](../src/bi_agent/tools/sql_guard.py#L288) |
| 数据库超时或其他服务异常 | 终止，记录错误。通用查询默认时限 3 秒，返回行上限 500 | [`sql_guard.py · execute_readonly_sql`](../src/bi_agent/tools/sql_guard.py#L216) |
| 模型服务异常 | 写入 model_service，当前生成路径结束 | [`sql_agent.py L254`](../src/bi_agent/agents/sql_agent.py#L254) |
| 开放统计超时 | 受限子进程默认 6 秒，按异常分类决定能否尝试或回退 | [`sandbox.py · run_restricted_pandas`](../src/bi_agent/tools/sandbox.py#L161) |
| 主管图异常 | 记录 supervisor_failed，返回错误响应 | [`supervisor.py L999`](../src/bi_agent/agents/supervisor.py#L999) |

模型客户端超时配置、MCP 调用等待、数据库执行期限和图步数分别生效。它们不能相加当作整轮的保证耗时。主管没有统一的任意工具连续调用循环，8 步限制也无法中断一个正在阻塞的外部操作。

## 3　完整回放　按月统计销售额，画出趋势图

**验证条件**　使用仓库的 [orders.csv](../data/samples/shop/orders.csv) 80 行合成订单，在临时副本创建单表工作区，关闭索引构建和本次回放中的 MCP 发现。预先安排分类和 SQL 的模型回复，真实执行主管图、提示构造、列校验、SQLite 查询、统计、Plotly 图形对象生成与追踪。没有调用在线模型。以下数字属于商店样例，不代表 Olist 全量数据。

**第一步**　分类预设为 analysis。工作区仅有 t1_orders。没有索引命中，取数专员从画像补入该表。候选 SQL 使用不存在的 revenue 列。这里故意给错列来观察反馈。

```sql
SELECT substr(order_date,1,7) AS month, ROUND(SUM(revenue),2) AS sales
FROM "t1_orders" GROUP BY 1 ORDER BY 1
```

**第二步**　校验记录 fixable_schema，第一次语句未进入数据库执行。回放模型接到的第二份提示中确实出现了前一条 SQL 和 `Failure: "未知列：revenue"`。预置的第二条候选如下。

```sql
SELECT substr(order_date,1,7) AS month, ROUND(SUM(amount),2) AS sales
FROM "t1_orders" GROUP BY 1 ORDER BY 1
```

**第三步**　amount 已是整单金额。按年月分组后返回 6 行，主管自动保存销售额口径 SUM(amount)。[`analytics.py · analyse`](../src/bi_agent/tools/analytics.py#L381) 识别时间列和数值列，[`analytics.py · _trend_bundle`](../src/bi_agent/tools/analytics.py#L424) 生成趋势和标签，[`analyst_agent.py · chart_node`](../src/bi_agent/agents/analyst_agent.py#L166) 构造 Plotly 折线图数据。页面在 [`universal_ui.py L400`](../src/bi_agent/universal_ui.py#L400) 渲染。本次独立回放验证到图形对象，未使用浏览器截图作为证据。

| 月份 | SQL 金额 | 从 CSV 按月独立累加 |
|---|---:|---:|
| 2024-01 | 18,104.90 | 18,104.90 |
| 2024-02 | 12,651.10 | 12,651.10 |
| 2024-03 | 19,739.00 | 19,739.00 |
| 2024-04 | 13,002.90 | 13,002.90 |
| 2024-05 | 21,596.50 | 21,596.50 |
| 2024-06 | 15,896.10 | 15,896.10 |
| 合计 | **100,990.50** | **100,990.50** |

五月较四月增加 8,593.60，环比约 +66.09%。六月较一月减少 2,208.80，首末变化约 −12.20%。两句话的比较基准不同。

**第四步**　下面按事件发生顺序精简本轮记录。状态、次数和错误码来自回放；箭头是阅读标记。

```text
supervisor_classify → sql_retrieve
sql_generate #1 → sql_check retry / fixable_schema
sql_generate #2 → sql_check ok → sql_execute #2 ok
supervisor_memory learned → analyst_compute → analyst_verify ok
supervisor_request ok
```

**对照实验**　连续三次都返回上述错误列。实际出现三次 sql_generate、三次 sql_check retry、零次 sql_execute，最后 supervisor_request error。原因在 [`sql_agent.py L295`](../src/bi_agent/agents/sql_agent.py#L295) 附近，校验先记录错误分类，再把耗尽次数后的内部状态改为 error。不要看到最后一个 retry 就断言还会执行第四次。

## 4　老师追问时怎么讲

> 我能在取数子图里指出一条真实回边。第一次查询用错字段，程序检查出未知列，把错误和原查询送回下一轮模型提示。通过校验才会查库，默认总共三次机会。这里我用固定回复复现了修正过程和终止条件，验证了系统如何处理反馈。真实模型能否自己改对还要另测。主管和 MCP 分支目前没有开放式的反复选工具机制。
