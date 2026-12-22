"""统一工作台的导航、工作区管理与分析交互。"""

import csv
import io
from pathlib import Path
from uuid import uuid4

import streamlit as st

from bi_agent import ui_elements as ui
from bi_agent.agents.supervisor import AssistantResponse, run_assistant
from bi_agent.ingestion.sources import SourceError
from bi_agent.ingestion.profiler import read_profiles
from bi_agent.memory import (
    MetricMemory,
    extract_filter,
    forget as forget_metric,
    load as load_metrics,
    save as save_metric,
)
from bi_agent.models import Config, DeepSeekModel, ModelError
from bi_agent.rag.embedding import prepare_embedder
from bi_agent.skills import audit_workspace
from bi_agent.skills.ecommerce import order_source
from bi_agent.telemetry import export_trace_summary
from bi_agent.tools.mcp_client import available_tools
from bi_agent.workspaces import (
    WorkspaceSummary,
    create_workspace,
    delete_workspace,
    list_workspaces,
    rebuild_index,
    rename_workspace,
    save_ecommerce_mapping,
)

TABLE_TYPES = ["csv", "tsv", "xlsx"]
DOC_TYPES = ["txt", "md"]
MAX_TURNS = 6


def _render_create_form(config: Config) -> None:
    """上传、命名并显式创建新工作区。

    参数：
        config: 全局配置。
    """
    st.caption("表格与文档在同一个入口选择，按扩展名自动分流：CSV / TSV / XLSX 建表，TXT / Markdown 作为业务文档。")
    mode = st.radio("上传方式", ["选择文件", "选择整个文件夹"], key="universal_upload_mode")
    if mode == "选择文件":
        items = st.file_uploader(
            "选择文件（可多选）",
            type=[*TABLE_TYPES, *DOC_TYPES],
            accept_multiple_files=True,
            key="universal_files",
            help="按住 Ctrl / Shift 一次选中多个文件，也可以把多个文件一起拖进虚线框。",
        )
    else:
        items = st.file_uploader(
            "选择文件夹",
            type=[*TABLE_TYPES, *DOC_TYPES],
            accept_multiple_files="directory",
            key="universal_folder",
            help="会读取所选文件夹及其子文件夹中的受支持文件，并保留相对路径。",
        )
    selected = list(items or [])
    suggestion = Path(selected[0].name.split("/")[0]).stem if selected else ""
    name = st.text_input(
        "工作区名称",
        key="universal_new_name",
        max_chars=40,
        placeholder=f"留空则用「{suggestion}」" if suggestion else "例如：销售数据 2024",
    )
    if st.button("创建并导入", key="build_universal", type="primary", disabled=not selected):
        payload = [(item.name, item.getvalue()) for item in selected]
        with st.spinner("正在建表、剖析结构并写入向量索引"):
            try:
                build = create_workspace(payload, config, display_name=name)
            except SourceError as exc:
                st.error(str(exc))
                return
            except Exception as exc:  # 不能因为一个坏文件就让整个页面崩掉
                st.error(f"建库失败：{exc}")
                return
        st.session_state.new_workspace_id = build.workspace.workspace_id
        _switch_workspace()
        if build.notices:
            st.session_state.universal_notices = list(build.notices)
        st.rerun()


PAGES = (
    ("home", "工作台", "home"),
    ("manage", "工作区管理", "folder_open"),
    ("health", "数据体检", "monitoring"),
    ("metrics", "指标口径", "track_changes"),
    ("tools", "外部工具", "work_outline"),
)


def _go(page: str, question: str = "") -> None:
    st.session_state["bi_page"] = page
    st.session_state["draft_question"] = question
    st.session_state.pop("confirm_delete", None)


def _switch_workspace() -> None:
    st.session_state.pop("universal_answer", None)
    st.session_state.pop("result_question", None)
    _go("home")


def _navigation(config: Config, spaces: list[WorkspaceSummary]) -> WorkspaceSummary | None:
    state = st.session_state
    labels = {item.workspace_id: item.name for item in spaces}
    requested = state.pop("new_workspace_id", None)
    if requested in labels:
        state.universal_active = requested
    if state.get("universal_active") not in labels:
        if labels:
            # 显式同步新值，避免前端保留已经移除的工作区名称。
            state.universal_active = next(iter(labels))
        else:
            state.pop("universal_active", None)
        if state.get("bi_page") not in (None, "tools", "upload", "manage"):
            _switch_workspace()
    page = state.setdefault("bi_page", "home")
    active = {"result": "home", "history": "home", "examples": "home", "upload": "manage"}.get(page, page)
    with st.sidebar:
        ui.brand()
        with st.container(key="bi_nav"):
            for name, label, symbol in PAGES:
                st.button(label, icon=f":material/{symbol}:", key=f"nav_{name}", width="stretch",
                          type="primary" if name == active else "tertiary", on_click=_go, args=(name,),
                          disabled=not spaces and name in {"health", "metrics"})
        ui.mascot()

    with st.container(key="topbar", horizontal=True, wrap=False, vertical_alignment="center"):
        st.html(f'<div class="current">{ui.icon("stack")}<b>当前工作区</b></div>', width="content")
        chosen = None
        if spaces:
            chosen = st.selectbox("当前工作区", list(labels), format_func=labels.get, key="universal_active",
                                  label_visibility="collapsed", on_change=_switch_workspace, width=220)
        else:
            st.caption("尚未创建")
        with st.popover("显示设置", icon=":material/light_mode:", key="appearance", help="显示设置"):
            st.markdown("**显示设置**")
            st.toggle("精简欢迎横幅", key="compact_home")
            st.toggle("放大正文", key="large_type")
        with st.popover("会话信息", icon=":material/account_circle:", key="session_info", help="当前会话"):
            st.markdown("**当前会话**")
            st.caption(f"工作区数量 · {len(spaces)}")
            st.caption(f"对话模型 · {config.model}" if config.api_key else "离线模式 · 未设置对话模型")
            st.caption("每个工作区在本次会话中保留最近 6 轮问答。")
    if state.get("large_type"):
        st.html("<style>.stApp { --bi-text: 18px; } .stApp [data-testid=stMarkdownContainer] p, "
                ".stApp textarea {font-size: 18px;}</style>")
    return next((space for space in spaces if space.workspace_id == chosen), None)


def _render_workspace_actions(config: Config, workspace: WorkspaceSummary) -> None:
    _render_workspace_header(workspace)
    with st.container(border=True, key="manage_card"):
        ui.title("管理当前工作区", "stack")
        new_name = st.text_input("工作区名称", value=workspace.name, key=f"rename_{workspace.workspace_id}",
                                 max_chars=40, help="更改显示名称，保留目录、数据和追踪编号。")
        with st.container(horizontal=True):
            if st.button("保存名称", key="save_workspace_name", type="primary"):
                if rename_workspace(config.workspace_dir, workspace.workspace_id, new_name):
                    st.toast("名称已更新")
                    st.rerun()
                else:
                    st.warning("名称不能为空。")
            if st.button("重建索引", key="rebuild_index", icon=":material/refresh:"):
                with st.spinner("正在重建向量索引"):
                    try:
                        result = rebuild_index(config, workspace.workspace_id)
                    except Exception as exc:
                        st.error(f"重建失败：{exc}")
                    else:
                        st.toast(f"索引已重建，共 {result.get('schema_chunks', 0)} 表、{result.get('doc_chunks', 0)} 段文档")
                        st.rerun()
            if st.button("删除工作区", key="delete_workspace", icon=":material/delete_outline:"):
                st.session_state.confirm_delete = workspace.workspace_id
        if st.session_state.get("confirm_delete") == workspace.workspace_id:
            st.warning(f"将删除「{workspace.name}」的全部数据、口径和索引，无法撤销。")
            with st.container(horizontal=True):
                if st.button("确认删除", key="confirm_workspace_delete"):
                    try:
                        delete_workspace(config.workspace_dir, workspace.workspace_id)
                    except OSError:
                        st.error("未能完成删除。请关闭正在使用该工作区的页面或程序，再重试。")
                    else:
                        _save_conversation(workspace.workspace_id, [])
                        _switch_workspace()
                        st.rerun()
                st.button("取消", on_click=_go, args=("manage",), key="cancel_workspace_delete")
    with st.container(border=True, key="profiles_card"):
        ui.title("数据表与字段", "stack")
        _render_tables(workspace)


def _render_tables(workspace: WorkspaceSummary) -> None:
    profiles = read_profiles(workspace.db_path)
    if not profiles:
        st.caption("此工作区仅包含文档。")
    for table in profiles:
        with st.expander(f"{table.table_name} · {table.row_count:,} 行 · {len(table.columns)} 列"):
            st.caption(table.source)
            st.dataframe([{"字段": col.name, "类型": col.logical_type, "空值率": f"{col.null_rate:.1%}",
                           "不同值": col.distinct_count} for col in table.columns], hide_index=True)


def _render_ecommerce(workspace: WorkspaceSummary) -> None:
    profiles = read_profiles(workspace.db_path)
    config = workspace.ecommerce
    standard = order_source(profiles, {})
    active = order_source(profiles, config)
    prefix = f"ecommerce_{workspace.workspace_id}"
    with st.expander("电商分析技能 · " + ("已启用" if active else "未启用"), expanded=True):
        if active:
            st.caption(active.describe())
            st.caption("可问「每月销售额趋势」「订单量是多少」「客单价是多少」。人工口径不同时转通用分析。")
        if standard:
            candidate = {"disabled": True} if active else {}
            label = "停用电商技能" if active else "启用 Olist 口径"
            if not active:
                st.caption(standard.describe())
        else:
            tables = {t.table_name: t for t in profiles if len(t.columns) >= 3}
            if not tables:
                st.caption("需上传至少含订单号、日期和金额的订单表。")
                return
            st.caption("仅适用于一行一单的表。请确认金额为整单销售额，所有行均应纳入统计。")
            names = list(tables)
            current = config.get("table")
            table = st.selectbox("订单表", names, index=names.index(current) if current in names else 0,
                                 key=prefix + "_table")
            columns = [col.name for col in tables[table].columns]
            candidate = {"table": table}
            for field, title, aliases in (
                ("key", "唯一订单号", ["order_id", "订单号"]),
                ("date", "订单日期", ["order_date", "date", "订单日期"]),
                ("amount", "整单销售额", ["amount", "sales", "销售额"]),
            ):
                options = [config.get(field), *aliases]
                index = next((columns.index(name) for name in options if name in columns), 0)
                candidate[field] = st.selectbox(title, columns, index=index, key=f"{prefix}_{table}_{field}")
            candidate["currency"] = st.text_input("币种代码", value=config.get("currency", "CNY"),
                                                  max_chars=3, key=prefix + "_currency").strip().upper()
            label = "确认并启用订单口径"
            if active and st.button("停用电商技能", key=prefix + "_disable"):
                save_ecommerce_mapping(workspace, {})
                st.session_state.pop("universal_answer", None)
                st.rerun()
        if st.button(label, key=prefix + "_apply"):
            if not standard and not order_source(profiles, candidate):
                st.warning("请选三个不同字段，订单号须唯一，日期和金额须类型正确且无空值，币种用三个英文字母。")
                return
            save_ecommerce_mapping(workspace, candidate)
            st.session_state.pop("universal_answer", None)
            st.rerun()


def _render_mcp_tools() -> None:
    with st.container(border=True, key="tools_card"):
        ui.title("外部工具", "puzzle", "通过 MCP 发现可用服务，提交问题后由主管调度工具。")
        refresh = st.button("重新发现", icon=":material/refresh:", key="refresh_tools")
        try:
            tools = available_tools(ttl=0) if refresh else available_tools()
        except Exception as exc:
            st.error(f"发现失败：{exc}")
            return
        if not tools:
            st.info("未发现可用工具，请检查 .mcp.json 中的服务配置和连接。")
            return
        st.caption(f"已发现 {len(tools)} 个工具")
        for i, tool in enumerate(tools):
            with st.container(border=True, key=f"tool_{i}_card"):
                st.markdown(f"**{tool.name}**")
                st.write(tool.description)
                state = "已声明只读" if tool.read_only else "可调用" if tool.allowed() else "已限制"
                st.caption(f"{tool.server} · {state}")
                if tool.schema:
                    with st.expander("参数说明"):
                        st.json(tool.schema)
        if any(tool.name == "fx_rate" for tool in tools) and st.session_state.get("universal_active"):
            st.button("试试汇率换算", key="try_fx", on_click=_go, args=("home", "把 100 美元折算成人民币"))


def _render_workspace_header(workspace: WorkspaceSummary) -> None:
    with st.container(border=True, key="summary_card"):
        st.markdown(f"#### {workspace.name}")
        bits = [workspace.describe(), f"索引 {workspace.index_status} · 向量 {workspace.embedding_backend or 'local'}"]
        if workspace.name != workspace.workspace_id:
            bits.append(f"编号 {workspace.workspace_id}")
        st.caption(" · ".join(bits))
        if workspace.sources:
            st.caption("来源：" + "、".join(workspace.sources))


def _render_flow(trace: dict) -> None:
    steps = trace.get("steps") or []
    if not steps:
        st.caption("没有记录到执行步骤。")
        return
    rows = []
    for step in steps:
        elapsed = step.get("elapsed_ms")
        if elapsed is None:
            shown = "—"
        elif int(elapsed) == 0:
            shown = "<1 ms"
        else:
            shown = f"{int(elapsed)} ms"
        rows.append(
            {
                "步骤": step.get("label") or step.get("step"),
                "状态": "完成" if step.get("status") in {"ok", "", None} else step.get("status"),
                "耗时": shown,
                "说明": _step_detail(step.get("detail") or {}),
            }
        )
    st.dataframe(rows, hide_index=True)
    tokens = []
    if trace.get("input_tokens"):
        tokens.append(f"输入 {trace['input_tokens']:,} tokens")
    if trace.get("output_tokens"):
        tokens.append(f"输出 {trace['output_tokens']:,} tokens")
    if tokens:
        st.caption(" · ".join(tokens))


def _step_detail(detail: dict) -> str:
    fields = (("metric", "指标"), ("period", "区间"), ("attempt", "尝试"),
              ("rows", "行数"), ("code", "原因"), ("error_code", "原因"))
    return " · ".join(f"{label} {detail[key]}" for key, label in fields if detail.get(key) is not None)


def _download_button(response: AssistantResponse) -> None:
    if response.rows is None or not response.rows.rows:
        return
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(response.rows.columns)
    writer.writerows(response.rows.rows)
    st.download_button(
        "下载明细 CSV",
        data=buffer.getvalue().encode("utf-8-sig"),
        file_name=f"{response.workspace_id}-{response.trace_id[:8]}.csv",
        mime="text/csv",
        key="download_detail",
    )


def _render_evidence(response: AssistantResponse) -> None:
    if response.sql:
        if response.rows is not None:
            st.html('<span class="bi-readonly">sqlglot 只读校验通过 · 单条 SELECT</span>')
        if response.trend_rows:
            st.caption("主图依据 · 分组归因")
        st.code(response.sql, language="sql")
        if response.rows and response.rows.params:
            st.caption("绑定参数（按 ? 顺序）　" + " · ".join(map(str, response.rows.params)))
        if response.trend_rows:
            with st.expander("首轮趋势的 SQL 与明细"):
                st.code(response.trend_rows.sql, language="sql")
                if response.trend_rows.params:
                    st.caption("绑定参数（按 ? 顺序）　" + " · ".join(map(str, response.trend_rows.params)))
                st.dataframe(response.trend_rows.as_dicts(), hide_index=True)
    else:
        st.info("本次没有执行 SQL。")
    rag = response.rag
    if rag is not None and rag.docs:
        st.subheader("资料召回")
        for hit in rag.docs:
            with st.expander(f"[{hit.doc_id}] {hit.source} · {hit.location}"):
                st.text(hit.text)
    if response.citations:
        st.caption("引用：" + "、".join(f"[{item}]" for item in response.citations))
    if rag is not None and rag.tables:
        st.subheader("命中数据表")
        st.caption("、".join(hit.table_name for hit in rag.tables))
    st.caption(f"追踪编号 {response.trace_id}")


def _render_answer(config: Config, response: AssistantResponse) -> None:
    trace = export_trace_summary(config.trace_path, response.trace_id)
    left, right = st.columns([1, 1.25], gap="medium")
    with left, st.container(border=True, key="analysis_card"):
        ui.title("分析结论", "bolt")
        if response.status == "ok":
            st.markdown(response.answer)
        elif response.status == "rejected":
            st.warning(response.answer)
        elif response.status == "clarify":
            st.info(response.answer)
        else:
            st.error(response.answer)
        with st.expander("多智能体执行流（耗时与 Token）"):
            _render_flow(trace)

    with right, st.container(border=True, key="chart_card"):
        charts, detail, evidence = st.tabs(["图表", "明细数据", "依据"])
        with charts:
            analysis = response.analysis
            if analysis is not None and analysis.chart_spec:
                st.plotly_chart(analysis.chart_spec, width="stretch")
            elif analysis is not None and len(analysis.rows) == 1:
                value = analysis.metrics.get("结果") or str(analysis.rows[0][-1])
                st.metric("查询结果", value)
                st.caption("这是单个数值，没有可绘制的图表；口径与依据见其他标签页。")
            elif analysis is not None:
                st.info(analysis.summary)
            else:
                st.info("本次没有可展示的图表。")
        with detail:
            if response.rows is not None and response.rows.rows:
                st.dataframe(
                    [dict(zip(response.rows.columns, row)) for row in response.rows.rows],
                    hide_index=True,
                )
                if response.rows.truncated:
                    st.caption("结果已按上限截断，请缩小查询范围。")
                _download_button(response)
            else:
                st.info("本次没有可展示的数据明细。")
        with evidence:
            _render_evidence(response)


def _conversation(workspace_id: str) -> list[dict]:
    return list(st.session_state.setdefault("universal_history", {}).get(workspace_id, []))


def _save_conversation(workspace_id: str, history: list[dict]) -> None:
    st.session_state.setdefault("universal_history", {})[workspace_id] = history[-MAX_TURNS:]


def _show_turn(turn: dict) -> None:
    if turn.get("response"):
        st.session_state.universal_answer = turn["response"]
        st.session_state.result_question = turn["question"]
        _go("result")
    else:
        _go("home", turn["question"])


def _clear_history(workspace_id: str) -> None:
    _save_conversation(workspace_id, [])
    st.session_state.pop("universal_answer", None)
    st.session_state.pop("result_question", None)
    _go("home")


def _ask(config: Config, workspace: WorkspaceSummary, *, followup: bool = False, ecommerce: bool = False) -> None:
    if followup:
        hint = "输入追问，沿用当前工作区的对话记忆…"
    elif ecommerce:
        hint = "例如：分析各月销售额趋势及原因。"
    elif workspace.table_count:
        hint = "例如：这份数据质量怎么样？"
    else:
        hint = "例如：请概括文档中的主要内容，并给出依据。"
    if "draft_question" in st.session_state:
        st.session_state.universal_question = st.session_state.pop("draft_question")
    with st.form("universal_question_form", border=False):
        question = st.text_area(
            "继续追问" if followup else "分析任务", label_visibility="collapsed",
            key="universal_question", height=88 if followup else 128, max_chars=2000,
            placeholder=hint,
        )
        with st.container(horizontal=True, key="submit_row"):
            submitted = st.form_submit_button("继续分析" if followup else "开始分析", type="primary",
                                              icon=":material/play_arrow:", key="ask_universal")
            st.form_submit_button("重置", key="reset_question", icon=":material/refresh:",
                                  on_click=_reset_question)
    if not submitted:
        return
    if not question.strip():
        st.warning("请输入问题。")
        return
    history = _conversation(workspace.workspace_id)
    # 追问沿用实际执行的问题。旧会话缺少改写结果时仍可使用原问。
    context = []
    for item in history:
        previous = item.get("response")
        context.append({
            "question": item["question"],
            "answer": item["answer"],
            "resolved_question": getattr(previous, "resolved_question", ""),
            "status": getattr(previous, "status", "ok"),
            "intent": getattr(previous, "intent", None),
        })
    model = None
    if config.api_key:
        try:
            model = DeepSeekModel(config)
        except ModelError as exc:
            st.warning(str(exc))
    with st.spinner("正在分析，请稍候…"):
        try:
            response = run_assistant(
                question, workspace=workspace, model=model, workspace_dir=config.workspace_dir,
                embedder_factory=lambda: prepare_embedder(config), trace_path=config.trace_path,
                trace_id=uuid4().hex, history=context,
            )
        except Exception as exc:
            st.error(f"分析未能完成：{exc}")
            return
    turn = {"question": question.strip(), "answer": response.answer, "response": response}
    _save_conversation(workspace.workspace_id, history + [turn])
    _show_turn(turn)
    st.rerun()


def _reset_question() -> None:
    st.session_state.universal_question = ""


def _examples(workspace: WorkspaceSummary, enabled: bool) -> list[str]:
    examples = ["数据质量怎么样？", "当前工作区的指标口径是什么？"] if workspace.table_count else []
    if enabled:
        examples[:0] = ["分析各月销售额趋势及原因", "各月订单量分别是多少？", "客单价是多少？"]
    if workspace.doc_count:
        examples.append("请概括文档中的主要制度和要求，并给出依据。")
    if not enabled and workspace.table_count:
        examples.append("这些表怎么关联？")
    return examples


def _question_links(items: list[dict], prefix: str) -> None:
    symbols = ("show_chart", "calendar_month", "sell", "query_stats", "description", "insights")
    for i, item in enumerate(items):
        text = item["question"]
        label = text if len(text) <= 24 else text[:23] + "…"
        st.button(label, key=f"{prefix}_{i}", icon=f":material/{symbols[i % len(symbols)]}:",
                  width="stretch", help=text if label != text else None,
                  type="tertiary", on_click=_show_turn, args=(item,))


def _render_home(config: Config, workspace: WorkspaceSummary, examples: bool = False) -> None:
    if not st.session_state.get("compact_home"):
        ui.welcome()
    enabled = bool(order_source(read_profiles(workspace.db_path), workspace.ecommerce))
    history = _conversation(workspace.workspace_id)
    samples = [{"question": q} for q in _examples(workspace, enabled)]
    with st.container(key="home_layout"):
        main, side = st.columns([1.55, 1], gap="medium")
        with main, st.container(key="task_panel", border=True):
            ui.title("通用多智能体分析", "bolt", "主管智能体协调取数与分析，生成可核对的结论。")
            ui.features()
            st.html('<h3 class="task-label">分析任务</h3>')
            with st.container(horizontal=True, key="task_modes"):
                for name, label, symbol in (("home", "文本提问", "edit_square"),
                                             ("upload", "上传文件", "cloud_upload"),
                                             ("examples", "示例问题", "grid_view")):
                    selected = name == ("examples" if examples else "home")
                    st.button(label, icon=f":material/{symbol}:", key=f"mode_{name}",
                              type="primary" if selected else "secondary", on_click=None if selected else _go, args=(name,))
            if examples:
                with st.container(key="example_list"):
                    _question_links(samples, "example")
            else:
                _ask(config, workspace, ecommerce=enabled)
        with side:
            with st.container(border=True, key="overview_panel"):
                ui.overview(workspace, enabled)
            with st.container(border=True, key="recent_panel"):
                with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                    ui.title("最近提问" if history else "试试这些问题", "clock")
                    st.button("查看全部", icon=":material/arrow_forward:", icon_position="right",
                              key="see_all", type="tertiary", on_click=_go,
                              args=("history" if history else "examples",))
                _question_links(list(reversed(history))[:3] if history else samples[:3], "recent")
                if 0 < len(history) < 3:
                    st.caption("本次会话保留最近 6 轮，点击问题可回看结果。")
    if not config.api_key:
        st.caption("离线模式 · 电商技能、资料检索、数据体检和口径核对可用。自由生成 SQL 需要配置 DEEPSEEK_API_KEY。")


def _render_result(config: Config, workspace: WorkspaceSummary) -> None:
    response = st.session_state.get("universal_answer")
    if not response or response.workspace_id != workspace.workspace_id:
        _go("home")
        st.rerun()
    history = _conversation(workspace.workspace_id)
    with st.container(horizontal=True, vertical_alignment="center", key="result_actions"):
        st.button("返回工作台", icon=":material/arrow_back:", key="back_home", on_click=_go, args=("home",))
        st.button(f"对话记忆 · {len(history)} 轮", icon=":material/history:", key="result_history",
                  on_click=_go, args=("history",))
    with st.container(border=True, key="result_heading"):
        ui.title(st.session_state.get("result_question", "分析结果"), "chart",
                 f"{workspace.name} · 本次分析耗时 {response.elapsed_ms / 1000:.2f} 秒")
        if response.analysis and response.analysis.kind in {"trend", "attribution", "contribution"}:
            ui.key_numbers(response.analysis.metrics)
    _render_answer(config, response)
    with st.container(border=True, key="followup_panel"):
        ui.title("继续追问", "robot")
        if history and history[-1].get("response") is not response:
            st.caption("正在回看历史回答。追问将使用该工作区最近的对话。")
        _ask(config, workspace, followup=True)


def _render_history(workspace: WorkspaceSummary) -> None:
    history = _conversation(workspace.workspace_id)
    with st.container(border=True, key="history_panel"):
        ui.title("最近提问", "clock", "本次会话保留最近 6 轮。打开已有结果不会重新执行查询。")
        _question_links(list(reversed(history)), "history")
        with st.container(horizontal=True):
            st.button("返回工作台", key="history_back", on_click=_go, args=("home",))
            st.button("清空对话记忆", key="clear_history", on_click=_clear_history, args=(workspace.workspace_id,))


def _render_memory_panel(workspace: WorkspaceSummary) -> None:
    """长期记忆：为这个工作区冻结下来的指标口径。

    参数：
        workspace: 当前工作区。
    """
    db_path = Path(workspace.db_path)
    remembered = load_metrics(db_path)
    st.markdown("**指标口径（记忆）**")
    if remembered:
        for metric in remembered.values():
            origin = "人工" if metric.source == "user" else "自动"
            st.caption(f"{metric.describe()} · {origin} · v{metric.version}")
    else:
        st.caption("还没有保存的口径。通用取数可自动记录简单聚合，电商技能的默认口径可通过「口径核对」查看。")

    last = st.session_state.get("universal_answer")
    suggested = extract_filter(last.sql) if last and last.workspace_id == workspace.workspace_id else ""
    if suggested:
        st.caption(f"上次查询带了过滤：{suggested}（想固定就填到下面）")

    term = st.text_input("指标名", key=f"metric_term_{workspace.workspace_id}", max_chars=20)
    expression = st.text_input(
        "算法", key=f"metric_expr_{workspace.workspace_id}", max_chars=120,
        placeholder="例如 SUM(price)",
    )
    filter_text = st.text_input(
        "过滤条件（可选）",
        key=f"metric_filter_{workspace.workspace_id}",
        max_chars=160,
        placeholder=suggested or "例如 order_status = 'delivered'",
        help="写在这里的条件会跟着口径一起注入后续查询，例如只统计已送达订单。",
    )
    columns = st.columns(2)
    if columns[0].button("记住口径", key="save_metric"):
        if not term.strip() or not expression.strip():
            st.warning("指标名和算法都要填。")
        else:
            save_metric(
                db_path,
                MetricMemory(
                    term=term.strip(),
                    expression=expression.strip(),
                    source="user",
                    filter=filter_text.strip(),
                ),
            )
            st.toast("已记住，人工口径不会被自动覆盖")
            st.rerun()
    if columns[1].button("清除全部", key="clear_metrics", disabled=not remembered):
        for existing in remembered:
            forget_metric(db_path, existing)
        st.rerun()


def _render_health(workspace: WorkspaceSummary) -> None:
    """数据体检；直接读已保存的剖析，只需一次很小的读取。

    参数：
        workspace: 当前工作区。
    """
    db_path = Path(workspace.db_path)
    try:
        report = audit_workspace(db_path)
    except Exception as exc:  # 剖析数据损坏也不能让工作台无法显示
        st.caption(f"体检暂时不可用：{exc}")
        return
    with st.expander(report.headline(), expanded=True):
        problems = [issue for issue in report.issues if issue.severity == "warn"]
        for issue in problems:
            st.caption(f"⚠ {issue.table}：{issue.message}")
        notes = [issue for issue in report.issues if issue.severity == "info"]
        for issue in notes:
            st.caption(f"· {issue.table}：{issue.message}")
        if report.coverage:
            st.caption("时间覆盖：")
            for line in report.coverage:
                st.caption(f"- {line}")
        if report.joins:
            st.markdown("**关联线索**")
            for hint in report.joins:
                st.caption(hint)
        if report.suggestions:
            st.markdown("**建议口径**")
            for index, suggestion in enumerate(report.suggestions):
                left, right = st.columns([3, 1])
                left.caption(suggestion.describe())
                if right.button("采用", key=f"adopt_{workspace.workspace_id}_{index}"):
                    save_metric(
                        db_path,
                        MetricMemory(suggestion.term, suggestion.expression, source="user"),
                    )
                    st.toast(f"已记住：{suggestion.term} = {suggestion.expression}")
                    st.rerun()
        else:
            st.caption("没有识别出可用的指标列，可以在「指标口径」里手动指定。")


def render_universal_workspace(config: Config) -> None:
    """以会话状态切换视图，工作区是所有页面共享的数据边界。"""
    workspace = _navigation(config, list_workspaces(config.workspace_dir))
    for notice in st.session_state.pop("universal_notices", []):
        st.warning(notice)
    page = st.session_state.bi_page
    if page == "tools":
        _render_mcp_tools()
    elif workspace is None or page == "upload":
        if not workspace:
            ui.welcome()
            st.info("还没有工作区。请上传表格或文档，创建第一个工作区。")
        else:
            st.button("返回工作台", key="upload_back", icon=":material/arrow_back:", on_click=_go, args=("home",))
        with st.container(border=True, key="upload_panel"):
            ui.title("新建工作区", "stack", "文件将导入独立工作区，保留已有工作区的数据。")
            _render_create_form(config)
    elif page == "manage":
        st.button("新建工作区", key="universal_new_toggle", type="primary", icon=":material/add:",
                  on_click=_go, args=("upload",))
        _render_workspace_actions(config, workspace)
    elif page == "metrics":
        with st.container(border=True, key="metrics_card"):
            ui.title("指标口径", "stack", "人工定义优先，口径只在当前工作区生效。")
            if workspace.table_count:
                _render_ecommerce(workspace)
            _render_memory_panel(workspace)
    elif page == "health":
        with st.container(border=True, key="health_card"):
            ui.title("数据体检", "chart", workspace.describe())
            _render_health(workspace)
        with st.container(border=True, key="fields_card"):
            ui.title("字段画像", "stack")
            _render_tables(workspace)
    elif page == "history":
        _render_history(workspace)
    elif page == "result":
        _render_result(config, workspace)
    else:
        _render_home(config, workspace, examples=page == "examples")
