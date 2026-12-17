# Olist BI 智能体

**Python · Streamlit · SQLite**

[启动工作台](#运行) · [验收与评测](#验收) · [两分钟业务演示](#两分钟业务演示)

- **先看演示**：在「功能演示」里体验单月查数、订单趋势和销售归因。未配置密钥时，可使用本地 Olist 快照运行预设示例。
- **核对结果**：在查询依据中查看参数化 SQL 和参数，并对照图表与明细。

通过自然语言分析 Olist 电商历史订单。系统把问题解析成指标、期间和维度，生成受限的参数化 SQL。分析节点用 Python 计算同环比、量价贡献与州或品类贡献，再输出图表、口径、SQL 和执行参数。

## 运行

在 Windows PowerShell 和 Python 3.12 环境下运行以下命令。已有项目虚拟环境时，使用其 Python 即可。

```powershell
python -m venv .venv
$biPython = ".\.venv\Scripts\python.exe"
& $biPython -m pip install -r requirements.lock
& $biPython -m pip install --no-deps -e .
```

从 [Olist 原始发布页](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 下载并解压数据。把 `olist_orders_dataset.csv`、`olist_order_items_dataset.csv`、`olist_order_payments_dataset.csv`、`olist_products_dataset.csv`、`olist_customers_dataset.csv` 放到 `data/raw/`。

```powershell
& $biPython scripts/init_db.py --csv-dir data/raw --db data/olist.db
& $biPython -m streamlit run app.py --server.address 127.0.0.1
```

打开 [本地页面](http://127.0.0.1:8501/)。在左侧选择「功能演示」，可以依次测试单月查数、订单趋势、销售归因、月份澄清和只读保护。尚未配置密钥时，页面使用本地 Olist 快照运行预设示例。右侧切换「结果与图表」「明细数据」「口径与 SQL」，查询依据展示实际执行的参数化 SQL 和参数。

### 分析自有订单数据

在页面顶部展开「导入或切换数据集」，上传订单 CSV，选择订单日期列、销售额列和币种，再点击「导入并启用」。可选映射包括订单编号、地区、品类和实付金额。CSV 需要表头，每行对应一笔订单。请先筛出应纳入分析的订单，金额列使用非负数字，日期可用 `YYYY-MM-DD` 或 `YYYY/MM/DD`。支持 UTF-8 或 GB18030 编码，文件上限为 15 MB、150,000 行。映射订单编号时会检查重复。

自有数据的可用月份依据文件记录生成，页面会标明记录覆盖的起止日期。程序使用本地临时 SQLite 快照完成分析，分析范围和功能取决于列映射。当前页面可以重新导入文件，或切回内置数据集。新浏览器会话可重新上传。

### 通用数据与知识库

在页面顶部选择「通用数据与知识库」。可通过「添加文件或 ZIP」选择资料，也可通过「选择本地文件夹」一次导入其中的文件和子文件夹。两个入口可以同时使用，选好后点击「建立知识库」。支持 CSV、TSV、XLSX、TXT、Markdown、DOCX、文字版 PDF，以及包含这些文件的 ZIP。文件夹上传会保留相对路径，方便区分不同目录下的同名文件。

表格首个非空行用作表头，Excel 会按工作表建立独立数据源。扫描版 PDF 请先识别成文字。上传总量上限为 40 MB，单文件上限为 20 MB，压缩包最多展开至 80 MB。切换工作台可以返回电商 BI。

- 输入「数据概览」查看文件、表格和数值列。输入「按部门汇总成本」可按一张表计算并显示筛选范围、分组结果和有效行数。多张表口径重叠时可使用表编号指定来源。
- 文档检索按问题匹配片段，回答下方可查看原文件和页、行或段落。默认本地处理，支持查看检索原文和简单表格统计。开启 DeepSeek 后，可用自然语言生成筛选计划并归纳文档。模型接收问题、候选表的表头和检索命中的文档片段，表格明细和数值计算留在本机。

### 使用真实模型

把 `.env.example` 复制成项目根目录下的 `.env`，在本机填入 `DEEPSEEK_API_KEY`，或通过 PowerShell 进程环境提供密钥。默认直连模型是 `deepseek-flash`。配置后页面默认进入「自由提问」，可手动输入新问题。「填入示例」只填充输入框，点击「提交分析」才调用模型。也可通过命令行执行：

```powershell
& $biPython -m bi_agent.cli "2017 年 12 月商品销售额为什么比上月低？按州和品类说明。"
```

数据、SQLite 文件、密钥、追踪文件以及本地评测产物使用 Git 忽略规则。在线模型接收用户提问和指标上下文，SQL 执行与原始交易数据保留在本地。

自由提问可输入「给我提出几个可以执行的提高销售额的办法」。系统检索项目内的电商运营手册，按相关度整理执行步骤与验证指标。「知识依据」显示条目编号和适用条件。这些内容供试点验证。也可以通过「功能演示 → 销售增长建议」查看预设流程。

## 验收

```powershell
& $biPython -m pytest -q
& $biPython -m evals.run_eval --variant v1 --split dev --backend replay --output artifacts/dev-replay.json
& $biPython -m evals.run_eval --variant v1 --split acceptance --backend replay --output artifacts/v1-olist-replay.json
```

预设评测把固定查询计划送入应用，仍使用真实 SQL、Python 报告与独立原始表查询进行对账。真实模型评测覆盖将自然语言转换为正确计划的能力，并另外计分。

```powershell
& $biPython -m evals.run_eval --variant v1 --split smoke --backend deepseek --max-calls 3 --output artifacts/deepseek-smoke.json
& $biPython -m evals.run_eval --variant v1 --split acceptance --backend deepseek --max-calls 30 --output artifacts/deepseek-v1.json
```

批量调用前核对预算。报告记录题数、按题结果、时延、模型用量与原始快照哈希。不同候选版本的评测文件可用 `python -m evals.compare_runs <baseline.json> <candidate.json>` 比较。目前先以单 Agent 交付，获取真实模型错题后再判断是否需要架构拆分。

### 阶段验证结果

| 阶段 | 已验证结果 |
| --- | --- |
| S0 数据底座 | 从 Kaggle 获取五张核心表，导入 99,441 笔订单。96,478 笔有效订单的订单级金额与明细金额对账一致 |
| S1 单 Agent 查数 | 固定计划覆盖 10 个对账案例。验证只允许访问批准的分析视图，查询结果达到上限时会标记或要求缩小范围 |
| S2 归因与评测 | 独立参考 SQL 核对真实 Olist 数据。预设计划 30/30，DeepSeek Flash 正式评测 28/30，两道写入请求均被拒绝 |
| S3 性能复盘 | 同批题均为 30/30。一次本地对照中 P95 从 5,390 ms 降至 2,625 ms。采用明细视图过滤并保留单 Agent |
| S4 页面交付 | 在浏览器复核 2017 年 12 月销售额环比 −26.50%、图表和 SQL 依据，并确认修改请求返回只读提示 |

## 数据与工程说明

- `load_olist_to_sqlite()` 检查主外键、记录样本覆盖和文件哈希。金额以整数分入库。先分别聚合明细和支付，再构建一单一行的订单视图。
- Olist 演示区间为 2017 年 1 月至 2018 年 8 月。首尾零散月份不参与比较。2017 年 1 月的首笔记录为 1 月 5 日，涉及当月的结论按快照已记录交易解释。
- `build_query_plan()` 解析指标和期间，`generate_sql()` 按指标和维度编译参数化查询。模型账号不能直接连接数据库，应用运行时只读。
- `execute_readonly_sql()` 同时限制语句、视图、执行时间和返回行数。明细查询发生可修复的结构错误时，支持的指标和维度可按同一口径从订单视图重试一次。
- `decompose_order_value()` 按先变订单量、后变客单价拆解。地区与品类贡献分开对账。数据可用于定位波动集中在哪些分组。
- `record_event()` 保存最小追踪信息到 `artifacts/traces.jsonl`。查看页面中对应的追踪编号，即可定位模型计划、查询尝试次数与耗时。

## 两分钟业务演示

1. 选「单月商品销售额」，打开查询依据，说明已送达、按购买时间、排除运费的口径。
2. 选「2017 年 12 月销售变化」，查看两期销售额、订单量与客单价贡献，再展开州或品类明细核对排序。
3. 选「只读请求验证」，展示业务用户在同一界面看到的拒绝结果。
4. 向运营试用者确认口径和图表能否支持其复盘，并记录一个具体追问。用同一条参考 SQL 复测改动。

阶段和验收规则见 [开发规划](BI智能体分阶段开发规划.md)。
