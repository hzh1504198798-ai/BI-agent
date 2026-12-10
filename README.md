# 通用多智能体 BI 分析台

上传任意业务表格与制度文档，用自然语言提问，由多个职责隔离的智能体协作完成
**检索 → 只读取数 → 混合分析 → 带依据的结论**。仓库同时保留一个已验收的
Olist 电商 BI 基线，用于回归对照。

## 运行

Windows + PowerShell + Python 3.12。

```powershell
python -m venv .venv
$bi = ".\.venv\Scripts\python.exe"
& $bi -m pip install -r requirements.lock
& $bi -m pip install --no-deps -e .
Copy-Item .env.example .env      # 填入 DEEPSEEK_API_KEY（可选 DASHSCOPE_API_KEY）
& $bi -m streamlit run app.py --server.address 127.0.0.1
```

打开 <http://127.0.0.1:8501>。不要用 `--system-site-packages` 建环境：那会让项目借到
系统里的旧版依赖，`streamlit` 版本对不上时页面直接报错。

Olist 基线需要额外导入数据：

```powershell
# 五张 CSV 放到 data/raw/ 后
& $bi scripts/init_db.py --csv-dir data/raw --db data/olist.db
```

## 三个工作台

| 工作台 | 用途 |
| --- | --- |
| **通用多智能体** | 新入口。上传 CSV/TSV/XLSX + TXT/MD，自动建表、剖析结构、建立向量索引，然后提问 |
| **电商 BI** | Olist 单智能体基线，保留作回归对照与演示兜底 |

> 早期的「通用数据与知识库」工作台已下线：它的表格聚合能力由通用工作台覆盖，
> 且后者多了 SQL 依据、图表、只读防护与追踪。副作用是 **PDF / DOCX 不再支持**，
> 业务文档请先转成 TXT 或 Markdown。

### 通用多智能体的使用流程

1. **左侧栏**是工作区导航：列表里点选切换，「＋ 新建工作区」展开上传表单。
2. 上传表单只有一个文件入口（或切换为选择整个文件夹），表格与文档一起选，系统按扩展名自动分流。
3. 填**工作区名称**（可留空，留空则按首个文件名命名），点「创建并导入」。工作区是显式创建的，
   不会因为选完文件就自动生成；名称随时可在「管理当前工作区 → 重命名」里改，改的只是显示名，
   目录与追踪编号保持不变。
4. 主区显示当前工作区的表数、行数、文档数与来源，然后在「提问」里输入问题，点「提交分析」。
5. 结果左侧是结论与折叠的**多智能体执行流**，右侧三个标签页分别是交互式 Plotly 图表、
   可下载的明细数据、以及带只读校验徽章的 SQL 与文档召回依据。

## 多智能体架构

```
Supervisor（意图识别与路由，不持有 SQL/计算工具）
  ├── 文档专员：检索业务文档，只允许引用真实片段
  ├── RAG + SQL 专员：检索表结构 → 生成只读 SQL → 校验 → 执行 → 有限自修正
  └── Analyst + Viz 专员：确定性统计优先，受限沙箱兜底，最后做数值核对
```

关键约束：

- **只读三层防护**：`sqlglot` 单语句校验 → `mode=ro` + `PRAGMA query_only` →
  授权回调 + 3 秒进度中断 + 结果行数上限。表和列都按真实目录核对，未知表是拒绝而不是探测。
- **列级校验防静默错数**：SQLite 会把不存在的 `"列名"` 当成字符串字面量，
  `SUM("salary")` 会返回 `0.0` 而不是报错。护栏会先比对真实列目录，把幻列转成可修复的
  错误交给自修正。
- **结论中的数字可追溯**：最终答案的数字全部来自 Analyst 的受校验输出；
  `verify_numbers()` 会把摘要里的每个数字与计算结果按显示精度比对。
- **向量索引可重建**：SQLite 是事实来源（表、画像、文档片段），Chroma 只是派生索引；
  索引缺失或异常时自动回落到关键词检索。

### Embedding 后端

DeepSeek 没有 embedding 接口，因此向量检索依赖第三方。项目实现了双后端：

- `dashscope`：阿里云 OpenAI 兼容端点（默认 `qwen3.7-text-embedding`；可用模型取决于账号与地域开通情况，
  以 `client.models.list()` 返回的清单为准）
- `local`：确定性字符 n-gram 哈希向量，离线、无需网络、跨进程可复现

`EMBEDDING_BACKEND=auto`（默认）会优先尝试在线，**鉴权成功但额度不可用时自动降级为本地**，
并把降级原因显示在页面上，不会阻塞建库、测试或演示。

## 评测

```powershell
# 单元与 UI 测试
& $bi -m pytest -q

# Olist 单智能体基线（30 题，离线回放）
& $bi -m evals.run_eval --variant v1 --split acceptance --backend replay

# 跨数据集多智能体评测（36 题：人事 18 + 电商 18）
& $bi -m evals.cross.build_cases                       # 由原始文件独立算出期望值
& $bi -m evals.cross_eval --backend replay --arm both --output artifacts/cross-replay.json
& $bi -m evals.cross_eval --backend deepseek --arm multi --output artifacts/cross-full.json

# 单 Agent 基线 vs 多 Agent 对照（同一批题）
& $bi -m evals.cross_eval --backend deepseek --arm both --ids H01,H06,H12,H14,H17,S02,S06,S11,S13,S15,S18
```

评测题集的期望值由 `evals/cross/build_cases.py` 用 pandas 从原始样本独立计算，
与 SQLite 通路互不影响。逐题结果、分类通过率、P50/P95 与 Token 都写入报告文件。

### 已记录结果

| 评测 | 结果 |
| --- | --- |
| 单元 + UI 测试 | 165 passed |
| Olist 基线（30 题，回放） | 30/30 |
| 跨数据集（36 题，真实模型） | **36/36**，P50 2.5s / P95 5.2s |
| 分题型 | 查数 9/9 · 多表 JOIN 4/4 · 口径 8/8 · 归因 6/6 · 文档 6/6 · 边界 3/3 |
| A/B（11 题同题） | 多 Agent 11/11 vs 单 Agent 7/11 |
| A/B 按判分类型 | 数值题 6/6 vs 6/6；语言题 5/5 vs 1/5 |
| A/B 延迟 | 多 Agent P50 2.7s vs 单 Agent 1.2s |

结论写明白：多智能体的收益不在 Text-to-SQL（数值题打平），而在**意图路由、文档问答与
拒答边界**；代价是大约 2 倍的延迟。

## 数据与工程说明

- `data/samples/hr`、`data/samples/shop` 是两套合成行业数据，生成脚本随仓库提交，
  可重复生成相同字节。
- 文件上限：单文件 20 MB、单次 40 MB、解压 80 MB、48 个文件；单表 15 万行、128 列。
- 日期统一存成 ISO 文本，金额列按实数存储并在展示层按两位小数舍入；
  逐分精确只保证在 Olist 基线（整数分入库）。
- 追踪写入 `artifacts/traces.jsonl`，按 `trace_id` 可回查每步耗时与 Token。
- `src/bi_agent/knowledge/category_zh.json` 把 Olist 的葡文/英文品类名映射成中文，
  图表与结论里显示中文；其他数据集可以在同一文件里补充取值别名。
- **指标记忆**：第一次问「销售额」时，平台把实际用到的算法（例如 `SUM(price)`）写进工作区数据库的
  `_bi_memory` 表，之后每个问题都复用它，并在答案末尾标注「口径：销售额 = SUM(price)」。
  因此同一问题反复提问得到同一个数。人工在「管理当前工作区 → 指标口径」里改过的定义优先级最高，
  自动捕获不会覆盖它。
- **对话记忆**：当前工作区的最近 6 轮问答留在会话里，追问（「那 12 月呢」）会带上历史。
- **技能**（确定性能力，不靠模型自由发挥）：
  - `数据体检`：读建库时的结构剖析，报告高缺失列、文本列存数字、时间覆盖、可关联线索，并**建议指标口径**；
    页面上的「采用」按钮会把它写进记忆。问「这个数据质量怎么样」也会走这条技能。
  - `口径核对`：列出当前工作区记住的每个指标及其来源（人工 / 自动）。
- **MCP 外部工具**：`.mcp.json` 声明 server，运行时通过 stdio 完成 `initialize → tools/list → tools/call`，
  工具会被自动发现并可由 Supervisor 路由。仓库自带一个只读示例 server
  （`scripts/mcp_datasource.py`：列目录、读 CSV 前几行、离线汇率折算），可直接问
  「把 100 美元折算成人民币」验证。**写类工具默认拒绝**（名称匹配 write/delete/drop… 或 server 未标
  `read_only` 时），以免绕过 SQL 的只读护栏。
- `.env`、`data/raw/`、`data/workspaces/`、`artifacts/` 都在忽略规则内。

## 已知限制

- **文档只支持 TXT / Markdown**。PDF、DOCX 需要先转成文字；扫描件请先做 OCR。
- **受限沙箱不是安全边界**：AST 白名单 + 子进程 + 超时能挡住误用与常规越权，
  挡不住有备而来的攻击者。它用于「模型生成的分析代码」这类低信任输入，不用于执行不可信代码。
- 大文件导入是同步的：100 万行约 50 秒（实测），200 MB 量级要数分钟，期间页面不能刷新。
- 跨数据集的自动 JOIN 依赖同名标识列推断，列名语义不一致时需要业务文档说明。
- 文档问答的召回基于向量/关键词，长文档的跨段推理能力有限。
- 在线向量已用 `qwen3.7-text-embedding` 验证：索引重建、检索排序与端到端提问均通过。
  但可调用的模型取决于账号与地域的开通情况（同一账号下 `text-embedding-v3/v4` 可能不可用），
  切换到不可用模型时会自动降级为本地向量并在页面标注原因。

## 两分钟演示

见 [演示脚本](docs/demo.md)。
